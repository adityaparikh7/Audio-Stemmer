import argparse
import gc
import hashlib
import json
import os

# Ensure PyTorch falls back to CPU for unsupported MPS operations.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
# Multi-threaded OpenMP segfaults RVC inference on macOS (same as tools.py)
os.environ["OMP_NUM_THREADS"] = "1"

import traceback
from contextlib import suppress
from urllib.parse import urlparse, parse_qs

import gradio as gr
import soundfile as sf
import sox
import torch
import yt_dlp
from pedalboard import Pedalboard, Reverb, Compressor, HighpassFilter
from pedalboard.io import AudioFile
from pydub import AudioSegment

from rvc import Config, load_hubert, get_vc, rvc_infer
from separator_models import (
    DEFAULT_VOCAL_MODEL,
    DEFAULT_INSTRUMENTAL_MODEL,
    DEFAULT_KARAOKE_MODEL,
    DEFAULT_DEREVERB_MODEL,
    DEFAULT_STEM_MODEL,
    separate_vocals_instrumental,
    separate_main_backup_vocals,
    apply_dereverb,
    separate_instrumental_stems,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rvc_models_dir = os.path.join(BASE_DIR, 'rvc_models')
output_dir = os.path.join(BASE_DIR, 'song_output')

# Records which separation models produced the cached stems in a song directory
SEPARATION_MANIFEST = 'separation.json'

# Part of the cached AI vocals' file name. Bump it when the conversion code changes what the
# same settings produce, so vocals converted by older code aren't reused.
CONVERSION_REVISION = 2


def get_youtube_video_id(url, ignore_playlist=True):
    """
    Examples:
    http://youtu.be/SA2iWivDJiE
    http://www.youtube.com/watch?v=_oPAwA_Udwc&feature=feedu
    http://www.youtube.com/embed/SA2iWivDJiE
    http://www.youtube.com/v/SA2iWivDJiE?version=3&amp;hl=en_US
    """
    query = urlparse(url)
    if query.hostname == 'youtu.be':
        if query.path[1:] == 'watch':
            return query.query[2:]
        return query.path[1:]

    if query.hostname in {'www.youtube.com', 'youtube.com', 'music.youtube.com'}:
        if not ignore_playlist:
            # use case: get playlist id not current video in playlist
            with suppress(KeyError):
                return parse_qs(query.query)['list'][0]
        if query.path == '/watch':
            return parse_qs(query.query)['v'][0]
        if query.path[:7] == '/watch/':
            return query.path.split('/')[1]
        if query.path[:7] == '/embed/':
            return query.path.split('/')[2]
        if query.path[:3] == '/v/':
            return query.path.split('/')[2]

    # returns None for invalid YouTube url
    return None


def yt_download(link, out_dir):
    ydl_opts = {
        'format': 'bestaudio',
        'outtmpl': os.path.join(out_dir, '%(title)s'),
        'nocheckcertificate': True,
        'ignoreerrors': True,
        'no_warnings': True,
        'quiet': True,
        'extractaudio': True,
        # Decode to WAV. Re-encoding the stream to MP3 is a second lossy pass, and the
        # separation models then have to work through its artifacts.
        'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'wav'}],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        result = ydl.extract_info(link, download=True)
        # ignoreerrors makes yt_dlp return None instead of raising
        if result is None:
            raise Exception(f'Failed to download {link}.')
        download_path = ydl.prepare_filename(result, outtmpl=os.path.join(out_dir, '%(title)s.wav'))

    return download_path


def raise_exception(error_msg, is_webui):
    if is_webui:
        raise gr.Error(error_msg)
    else:
        raise Exception(error_msg)


def get_rvc_model(voice_model, is_webui):
    rvc_model_filename, rvc_index_filename = None, None
    model_dir = os.path.join(rvc_models_dir, voice_model)
    for file in os.listdir(model_dir):
        ext = os.path.splitext(file)[1]
        if ext == '.pth':
            rvc_model_filename = file
        if ext == '.index':
            rvc_index_filename = file

    if rvc_model_filename is None:
        error_msg = f'No model file exists in {model_dir}.'
        raise_exception(error_msg, is_webui)

    return os.path.join(model_dir, rvc_model_filename), os.path.join(model_dir, rvc_index_filename) if rvc_index_filename else ''


def get_audio_paths(song_dir):
    orig_song_path = None
    instrumentals_path = None
    main_vocals_path = None
    main_vocals_dereverb_path = None
    backup_vocals_path = None
    stem_paths = {}

    for file in os.listdir(song_dir):
        if file.endswith('_Instrumental.wav'):
            instrumentals_path = os.path.join(song_dir, file)
            orig_song_path = instrumentals_path[:-len('_Instrumental.wav')] + '.wav'

        elif file.endswith('_Vocals_Main_DeReverb.wav'):
            main_vocals_dereverb_path = os.path.join(song_dir, file)

        elif file.endswith('_Vocals_Main.wav'):
            main_vocals_path = os.path.join(song_dir, file)

        elif file.endswith('_Vocals_Backup.wav'):
            backup_vocals_path = os.path.join(song_dir, file)

        elif file.endswith('_Stem_Drums.wav'):
            stem_paths['drums'] = os.path.join(song_dir, file)
        elif file.endswith('_Stem_Bass.wav'):
            stem_paths['bass'] = os.path.join(song_dir, file)
        elif file.endswith('_Stem_Guitar.wav'):
            stem_paths['guitar'] = os.path.join(song_dir, file)
        elif file.endswith('_Stem_Piano.wav'):
            stem_paths['piano'] = os.path.join(song_dir, file)
        elif file.endswith('_Stem_Other.wav'):
            stem_paths['other'] = os.path.join(song_dir, file)
        elif file.endswith('_Stem_Vocal_Remnants.wav'):
            stem_paths['vocal_remnants'] = os.path.join(song_dir, file)

    # With de-reverb skipped, the main vocals are the RVC input
    if main_vocals_dereverb_path is None:
        main_vocals_dereverb_path = main_vocals_path

    return orig_song_path, instrumentals_path, main_vocals_dereverb_path, backup_vocals_path, stem_paths


def read_separation_manifest(song_dir):
    try:
        with open(os.path.join(song_dir, SEPARATION_MANIFEST), encoding='utf8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def write_separation_manifest(song_dir, manifest):
    with open(os.path.join(song_dir, SEPARATION_MANIFEST), 'w', encoding='utf8') as f:
        json.dump(manifest, f, indent=2)


def pitch_shift(audio_path, pitch_change):
    output_path = f'{os.path.splitext(audio_path)[0]}_p{pitch_change}.wav'
    if not os.path.exists(output_path):
        y, sr = sf.read(audio_path)
        tfm = sox.Transformer()
        tfm.pitch(pitch_change)
        y_shifted = tfm.build_array(input_array=y, sample_rate_in=sr)
        sf.write(output_path, y_shifted, sr)

    return output_path


def get_hash(filepath):
    with open(filepath, 'rb') as f:
        file_hash = hashlib.blake2b()
        while chunk := f.read(8192):
            file_hash.update(chunk)

    return file_hash.hexdigest()[:11]


def display_progress(message, percent, is_webui, progress=None):
    if is_webui:
        progress(percent, desc=message)
    else:
        print(message)


def separate_stems(instrumentals_path, song_dir, stem_model, base_name):
    # Drop stems from an earlier run so a model with fewer stems doesn't leave stale ones behind
    for file in os.listdir(song_dir):
        if file.startswith(f'{base_name}_Stem_'):
            os.remove(os.path.join(song_dir, file))

    return separate_instrumental_stems(instrumentals_path, song_dir, model_display_name=stem_model, base_name=base_name)


def preprocess_song(song_input, song_id, is_webui, input_type,
                    vocal_model=None, karaoke_model=None, dereverb_model=None,
                    stem_model=None, instrumental_model=None, progress=None):
    song_output_dir = os.path.join(output_dir, song_id)
    if input_type == 'yt':
        display_progress('[~] Downloading song...', 0, is_webui, progress)
        song_link = song_input.split('&')[0]
        orig_song_path = yt_download(song_link, song_output_dir)
    else:
        orig_song_path = song_input

    base_name = os.path.splitext(os.path.basename(orig_song_path))[0]

    display_progress('[~] Separating Vocals from Instrumental...', 0.1, is_webui, progress)
    vocals_path, instrumentals_path = separate_vocals_instrumental(
        orig_song_path, song_output_dir, model_display_name=vocal_model, base_name=base_name,
        instrumental_model_display_name=instrumental_model
    )

    display_progress('[~] Separating Main Vocals from Backup Vocals...', 0.2, is_webui, progress)
    main_vocals_path, backup_vocals_path = separate_main_backup_vocals(
        vocals_path, song_output_dir, model_display_name=karaoke_model, base_name=base_name
    )

    display_progress('[~] Applying DeReverb to Vocals...', 0.3, is_webui, progress)
    main_vocals_dereverb_path = apply_dereverb(
        main_vocals_path, song_output_dir, model_display_name=dereverb_model, base_name=base_name
    )
    if main_vocals_dereverb_path == main_vocals_path:
        # De-reverb skipped: a de-reverb left from an earlier run would otherwise be picked up from the cache
        with suppress(FileNotFoundError):
            os.remove(os.path.join(song_output_dir, f'{base_name}_Vocals_Main_DeReverb.wav'))

    # Optional: separate instrumental into individual stems
    stem_paths = {}
    if stem_model is not None:
        display_progress('[~] Separating Instrumental into Stems (drums, bass, guitar, piano)...', 0.4, is_webui, progress)
        stem_paths = separate_stems(instrumentals_path, song_output_dir, stem_model, base_name)

    return orig_song_path, vocals_path, instrumentals_path, main_vocals_path, backup_vocals_path, main_vocals_dereverb_path, stem_paths


def voice_change(voice_model, vocals_path, output_path, pitch_change, f0_method, index_rate, filter_radius, rms_mix_rate, protect, crepe_hop_length, is_webui):
    rvc_model_path, rvc_index_path = get_rvc_model(voice_model, is_webui)
    # Auto-detect device — Mac uses CPU + float32 for reliable output
    if torch.cuda.is_available():
        device = 'cuda:0'
        is_half = True
    else:
        device = 'cpu'
        is_half = False
    config = Config(device, is_half)
    hubert_model = load_hubert(device, config.is_half, os.path.join(rvc_models_dir, 'hubert_base.pt'))
    cpt, version, net_g, tgt_sr, vc = get_vc(device, config.is_half, config, rvc_model_path)

    # convert main vocals
    rvc_infer(rvc_index_path, index_rate, vocals_path, output_path, pitch_change, f0_method, cpt, version, net_g, filter_radius, tgt_sr, rms_mix_rate, protect, crepe_hop_length, vc, hubert_model)
    del hubert_model, cpt
    gc.collect()


def add_audio_effects(audio_path, reverb_rm_size, reverb_wet, reverb_dry, reverb_damping):
    output_path = f'{os.path.splitext(audio_path)[0]}_mixed.wav'

    # Initialize audio effects plugins
    board = Pedalboard(
        [
            HighpassFilter(),
            Compressor(ratio=4, threshold_db=-15),
            Reverb(room_size=reverb_rm_size, dry_level=reverb_dry, wet_level=reverb_wet, damping=reverb_damping)
         ]
    )

    with AudioFile(audio_path) as f:
        with AudioFile(output_path, 'w', f.samplerate, f.num_channels) as o:
            # Read one second of audio at a time, until the file is empty:
            while f.tell() < f.frames:
                chunk = f.read(int(f.samplerate))
                effected = board(chunk, f.samplerate, reset=False)
                o.write(effected)

    return output_path


def combine_audio(audio_paths, output_path, main_gain, backup_gain, inst_gain, output_format, stem_gains=None):
    main_vocal_audio = AudioSegment.from_wav(audio_paths[0]) - 4 + main_gain
    backup_vocal_audio = AudioSegment.from_wav(audio_paths[1]) - 6 + backup_gain

    if stem_gains and isinstance(audio_paths[2], dict):
        # Stem-aware mixing: audio_paths[2] is a dict of stem_name -> file_path
        stem_paths = audio_paths[2]
        instrumental_audio = None
        for stem_name, stem_path in stem_paths.items():
            if stem_name == 'vocal_remnants':
                continue  # Don't mix vocal remnants into the output
            if not os.path.exists(stem_path):
                continue
            gain = stem_gains.get(stem_name, 0)
            stem_audio = AudioSegment.from_wav(stem_path) - 7 + gain
            if instrumental_audio is None:
                instrumental_audio = stem_audio
            else:
                instrumental_audio = instrumental_audio.overlay(stem_audio)
        if instrumental_audio is None:
            # Fallback: silence
            instrumental_audio = AudioSegment.silent(duration=len(main_vocal_audio))
    else:
        # Legacy mode: single instrumental file
        instrumental_audio = AudioSegment.from_wav(audio_paths[2]) - 7 + inst_gain

    main_vocal_audio.overlay(backup_vocal_audio).overlay(instrumental_audio).export(output_path, format=output_format)


def song_cover_pipeline(song_input, voice_model, pitch_change, keep_files,
                        is_webui=0, main_gain=0, backup_gain=0, inst_gain=0, index_rate=0.5, filter_radius=3,
                        rms_mix_rate=0.25, f0_method='rmvpe', crepe_hop_length=128, protect=0.33, pitch_change_all=0,
                        reverb_rm_size=0.15, reverb_wet=0.2, reverb_dry=0.8, reverb_damping=0.7, output_format='mp3',
                        vocal_model=None, karaoke_model=None, dereverb_model=None,
                        stem_model=None, drums_gain=0, bass_gain=0, guitar_gain=0, piano_gain=0, other_inst_gain=0,
                        instrumental_model=None, progress=gr.Progress()):
    try:
        if not song_input or not voice_model:
            raise_exception('Ensure that the song input field and voice model field is filled.', is_webui)

        display_progress('[~] Starting AI Cover Generation Pipeline...', 0, is_webui, progress)

        # if youtube url
        if urlparse(song_input).scheme == 'https':
            input_type = 'yt'
            song_id = get_youtube_video_id(song_input)
            if song_id is None:
                error_msg = 'Invalid YouTube url.'
                raise_exception(error_msg, is_webui)

        # local audio file
        else:
            input_type = 'local'
            song_input = song_input.strip('\"')
            if os.path.exists(song_input):
                song_id = get_hash(song_input)
            else:
                error_msg = f'{song_input} does not exist.'
                song_id = None
                raise_exception(error_msg, is_webui)

        song_dir = os.path.join(output_dir, song_id)
        os.makedirs(song_dir, exist_ok=True)

        # Cached stems are only reusable if the same separation models produced them
        separation_models = {
            'vocal_model': vocal_model or DEFAULT_VOCAL_MODEL,
            'instrumental_model': instrumental_model or DEFAULT_INSTRUMENTAL_MODEL,
            'karaoke_model': karaoke_model or DEFAULT_KARAOKE_MODEL,
            'dereverb_model': dereverb_model or DEFAULT_DEREVERB_MODEL,
        }
        manifest = read_separation_manifest(song_dir)
        models_changed = any(manifest.get(key) != value for key, value in separation_models.items())
        paths = get_audio_paths(song_dir)
        vocals_path, main_vocals_path = None, None

        # if any of the core audio files aren't available, came from other models, or keep intermediate files, rerun preprocess
        if any(path is None for path in paths[:4]) or models_changed or keep_files:
            orig_song_path, vocals_path, instrumentals_path, main_vocals_path, backup_vocals_path, main_vocals_dereverb_path, stem_paths = preprocess_song(
                song_input, song_id, is_webui, input_type,
                vocal_model=vocal_model, karaoke_model=karaoke_model, dereverb_model=dereverb_model,
                stem_model=stem_model, instrumental_model=instrumental_model,
                progress=progress
            )
            write_separation_manifest(song_dir, {**separation_models, 'stem_model': stem_model})
        else:
            orig_song_path, instrumentals_path, main_vocals_dereverb_path, backup_vocals_path, stem_paths = paths
            # If stems were requested but not cached from this stem model, run stem separation only
            if stem_model and (not stem_paths or manifest.get('stem_model') != stem_model):
                display_progress('[~] Separating Instrumental into Stems...', 0.4, is_webui, progress)
                base_name = os.path.splitext(os.path.basename(orig_song_path))[0]
                stem_paths = separate_stems(instrumentals_path, song_dir, stem_model, base_name)
                write_separation_manifest(song_dir, {**manifest, 'stem_model': stem_model})

        song_base_name = os.path.splitext(os.path.basename(orig_song_path))[0]
        pitch_change = pitch_change * 12 + pitch_change_all
        ai_vocals_path = os.path.join(song_dir, f'{song_base_name}_{voice_model}_p{pitch_change}_i{index_rate}_fr{filter_radius}_rms{rms_mix_rate}_pro{protect}_{f0_method}{"" if f0_method != "mangio-crepe" else f"_{crepe_hop_length}"}_r{CONVERSION_REVISION}.wav')
        ai_cover_path = os.path.join(song_dir, f'{song_base_name} ({voice_model} Ver).{output_format}')

        # AI vocals converted from another model's stems are stale even if the RVC settings match
        if models_changed or not os.path.exists(ai_vocals_path):
            display_progress('[~] Converting voice using RVC...', 0.5, is_webui, progress)
            voice_change(voice_model, main_vocals_dereverb_path, ai_vocals_path, pitch_change, f0_method, index_rate, filter_radius, rms_mix_rate, protect, crepe_hop_length, is_webui)

        display_progress('[~] Applying audio effects to Vocals...', 0.8, is_webui, progress)
        ai_vocals_mixed_path = add_audio_effects(ai_vocals_path, reverb_rm_size, reverb_wet, reverb_dry, reverb_damping)

        if pitch_change_all != 0:
            display_progress('[~] Applying overall pitch change', 0.85, is_webui, progress)
            if stem_paths and stem_model:
                # Apply pitch shift to each stem individually
                for stem_name in list(stem_paths.keys()):
                    if stem_name == 'vocal_remnants':
                        continue
                    stem_paths[stem_name] = pitch_shift(stem_paths[stem_name], pitch_change_all)
            else:
                instrumentals_path = pitch_shift(instrumentals_path, pitch_change_all)
            backup_vocals_path = pitch_shift(backup_vocals_path, pitch_change_all)

        display_progress('[~] Combining AI Vocals and Instrumentals...', 0.9, is_webui, progress)
        if stem_paths and stem_model:
            stem_gains = {
                'drums': drums_gain,
                'bass': bass_gain,
                'guitar': guitar_gain,
                'piano': piano_gain,
                'other': other_inst_gain,
            }
            combine_audio([ai_vocals_mixed_path, backup_vocals_path, stem_paths], ai_cover_path, main_gain, backup_gain, inst_gain, output_format, stem_gains=stem_gains)
        else:
            combine_audio([ai_vocals_mixed_path, backup_vocals_path, instrumentals_path], ai_cover_path, main_gain, backup_gain, inst_gain, output_format)

        if not keep_files:
            display_progress('[~] Removing intermediate audio files...', 0.95, is_webui, progress)
            intermediate_files = [vocals_path, ai_vocals_mixed_path,
                                  os.path.join(song_dir, f'{song_base_name}_Vocals_Main_Reverb.wav')]
            # With de-reverb skipped, the main vocals are the cached RVC input
            if main_vocals_path != main_vocals_dereverb_path:
                intermediate_files.append(main_vocals_path)
            # Only a downloaded song lives in song_dir; never delete a user's local file
            if input_type == 'yt':
                intermediate_files.append(orig_song_path)
            if pitch_change_all != 0:
                if stem_paths and stem_model:
                    intermediate_files.extend(path for name, path in stem_paths.items() if name != 'vocal_remnants')
                else:
                    intermediate_files.append(instrumentals_path)
                intermediate_files.append(backup_vocals_path)
            for file in intermediate_files:
                if file and os.path.exists(file):
                    os.remove(file)

        return ai_cover_path

    except Exception as e:
        traceback.print_exc()
        raise_exception(str(e), is_webui)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate a AI cover song in the song_output/id directory.', add_help=True)
    parser.add_argument('-i', '--song-input', type=str, required=True, help='Link to a YouTube video or the filepath to a local mp3/wav file to create an AI cover of')
    parser.add_argument('-dir', '--rvc-dirname', type=str, required=True, help='Name of the folder in the rvc_models directory containing the RVC model file and optional index file to use')
    parser.add_argument('-p', '--pitch-change', type=int, required=True, help='Change the pitch of AI Vocals only. Generally, use 1 for male to female and -1 for vice-versa. (Octaves)')
    parser.add_argument('-k', '--keep-files', action=argparse.BooleanOptionalAction, help='Whether to keep all intermediate audio files generated in the song_output/id directory, e.g. Isolated Vocals/Instrumentals')
    parser.add_argument('-ir', '--index-rate', type=float, default=0.5, help='A decimal number e.g. 0.5, used to reduce/resolve the timbre leakage problem. If set to 1, more biased towards the timbre quality of the training dataset')
    parser.add_argument('-fr', '--filter-radius', type=int, default=3, help='A number between 0 and 7. If >=3: apply median filtering to the harvested pitch results. The value represents the filter radius and can reduce breathiness.')
    parser.add_argument('-rms', '--rms-mix-rate', type=float, default=0.25, help="A decimal number e.g. 0.25. Control how much to use the original vocal's loudness (0) or a fixed loudness (1).")
    parser.add_argument('-palgo', '--pitch-detection-algo', type=str, default='rmvpe', help='Best option is rmvpe (clarity in vocals), then mangio-crepe (smoother vocals).')
    parser.add_argument('-hop', '--crepe-hop-length', type=int, default=128, help='If pitch detection algo is mangio-crepe, controls how often it checks for pitch changes in milliseconds. The higher the value, the faster the conversion and less risk of voice cracks, but there is less pitch accuracy. Recommended: 128.')
    parser.add_argument('-pro', '--protect', type=float, default=0.33, help='A decimal number e.g. 0.33. Protect voiceless consonants and breath sounds to prevent artifacts such as tearing in electronic music. Set to 0.5 to disable. Decrease the value to increase protection, but it may reduce indexing accuracy.')
    parser.add_argument('-mv', '--main-vol', type=int, default=0, help='Volume change for AI main vocals in decibels. Use -3 to decrease by 3 decibels and 3 to increase by 3 decibels')
    parser.add_argument('-bv', '--backup-vol', type=int, default=0, help='Volume change for backup vocals in decibels')
    parser.add_argument('-iv', '--inst-vol', type=int, default=0, help='Volume change for instrumentals in decibels')
    parser.add_argument('-pall', '--pitch-change-all', type=int, default=0, help='Change the pitch/key of vocals and instrumentals. Changing this slightly reduces sound quality')
    parser.add_argument('-rsize', '--reverb-size', type=float, default=0.15, help='Reverb room size between 0 and 1')
    parser.add_argument('-rwet', '--reverb-wetness', type=float, default=0.2, help='Reverb wet level between 0 and 1')
    parser.add_argument('-rdry', '--reverb-dryness', type=float, default=0.8, help='Reverb dry level between 0 and 1')
    parser.add_argument('-rdamp', '--reverb-damping', type=float, default=0.7, help='Reverb damping between 0 and 1')
    parser.add_argument('-oformat', '--output-format', type=str, default='mp3', help='Output format of audio file. mp3 for smaller file size, wav for best quality')
    parser.add_argument('--vocal-model', type=str, default=None, help=f'Model the vocals come from: a display name from the WebUI or a model filename. Default: {DEFAULT_VOCAL_MODEL}')
    parser.add_argument('--instrumental-model', type=str, default=None, help=f'Model the instrumental comes from. Default: {DEFAULT_INSTRUMENTAL_MODEL}')
    parser.add_argument('--karaoke-model', type=str, default=None, help=f'Model that splits main from backup vocals. Default: {DEFAULT_KARAOKE_MODEL}')
    parser.add_argument('--dereverb-model', type=str, default=None, help=f'Model that removes reverb from the main vocals. Default: {DEFAULT_DEREVERB_MODEL}')
    parser.add_argument('--enable-stems', action='store_true', default=False, help='Enable instrumental stem separation into drums, bass, guitar, piano, and other')
    parser.add_argument('--stem-model', type=str, default=None, help=f'Stem separation model display name. Default: {DEFAULT_STEM_MODEL}')
    parser.add_argument('--drums-vol', type=int, default=0, help='Volume change for drums stem in decibels')
    parser.add_argument('--bass-vol', type=int, default=0, help='Volume change for bass stem in decibels')
    parser.add_argument('--guitar-vol', type=int, default=0, help='Volume change for guitar stem in decibels')
    parser.add_argument('--piano-vol', type=int, default=0, help='Volume change for piano stem in decibels')
    parser.add_argument('--other-inst-vol', type=int, default=0, help='Volume change for other instruments stem in decibels')
    args = parser.parse_args()

    rvc_dirname = args.rvc_dirname
    if not os.path.exists(os.path.join(rvc_models_dir, rvc_dirname)):
        raise Exception(f'The folder {os.path.join(rvc_models_dir, rvc_dirname)} does not exist.')

    stem_model_arg = args.stem_model if args.enable_stems else None
    if args.enable_stems and stem_model_arg is None:
        stem_model_arg = DEFAULT_STEM_MODEL

    cover_path = song_cover_pipeline(args.song_input, rvc_dirname, args.pitch_change, args.keep_files,
                                     main_gain=args.main_vol, backup_gain=args.backup_vol, inst_gain=args.inst_vol,
                                     index_rate=args.index_rate, filter_radius=args.filter_radius,
                                     rms_mix_rate=args.rms_mix_rate, f0_method=args.pitch_detection_algo,
                                     crepe_hop_length=args.crepe_hop_length, protect=args.protect,
                                     pitch_change_all=args.pitch_change_all,
                                     reverb_rm_size=args.reverb_size, reverb_wet=args.reverb_wetness,
                                     reverb_dry=args.reverb_dryness, reverb_damping=args.reverb_damping,
                                     output_format=args.output_format,
                                     vocal_model=args.vocal_model, instrumental_model=args.instrumental_model,
                                     karaoke_model=args.karaoke_model, dereverb_model=args.dereverb_model,
                                     stem_model=stem_model_arg,
                                     drums_gain=args.drums_vol, bass_gain=args.bass_vol,
                                     guitar_gain=args.guitar_vol, piano_gain=args.piano_vol,
                                     other_inst_gain=args.other_inst_vol)
    print(f'[+] Cover generated at {cover_path}')

