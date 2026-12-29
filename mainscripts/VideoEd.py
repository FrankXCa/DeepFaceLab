import shutil
import subprocess
import sys
from fractions import Fraction
from uuid import uuid4
import ffmpeg
from pathlib import Path
from core import pathex
from core.interact import interact as io


def _make_output_stage(parent):
    stage = parent / f'.videoed-{uuid4().hex}'
    stage.mkdir()
    return stage


def _clean_output_stage(stage, published=False):
    try:
        backup = stage / 'previous'
        if not published and backup.is_dir() and any(backup.iterdir()):
            print(f'Original frames retained for recovery in "{backup}".', file=sys.stderr)
            return
        shutil.rmtree(stage)
    except OSError as error:
        print(f'Could not clean temporary VideoEd output "{stage}": {error}', file=sys.stderr)


def _move_to_vacant(source, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Destination already exists: "{destination}"')
    source.rename(destination)


def _publish_frames(frames, output_path, stage, extension):
    originals = pathex.get_image_paths(output_path, [extension], return_Path_class=True)
    _replace_frames(((frame, output_path / frame.name) for frame in frames), originals, stage)


def _replace_frames(replacements, originals, stage):
    for original in originals:
        if original.is_symlink() or not original.is_file():
            raise OSError(f'Cannot replace a non-regular frame path: "{original}"')

    backup = stage / 'previous'
    backup.mkdir()
    moved_originals = []
    published = []
    try:
        for original in originals:
            saved = backup / original.name
            original.rename(saved)
            moved_originals.append((saved, original))
        for frame, destination in replacements:
            _move_to_vacant(frame, destination)
            published.append((destination, frame))
    except OSError:
        for source, destination in reversed(moved_originals + published):
            # Retreat published frames before restoring their original names.
            try:
                _move_to_vacant(source, destination)
            except OSError as error:
                print(f'Could not roll back "{source}" to "{destination}": {error}',
                      file=sys.stderr)
        raise


def extract_video(input_file, output_dir, output_ext=None, fps=None):
    input_file_path = Path(input_file)
    output_path = Path(output_dir)

    if input_file_path.suffix == '.*':
        input_file_path = pathex.get_first_file_by_stem (input_file_path.parent, input_file_path.stem)

    if input_file_path is None or not input_file_path.is_file():
        io.log_err("input_file not found.")
        return 1

    if fps is None:
        fps = io.input_int ("Enter FPS", 0, help_message="How many frames of every second of the video will be extracted. 0 - full fps")

    if output_ext is None:
        output_ext = io.input_str ("Output image format", "png", ["png","jpg"], help_message="png is lossless, but extraction is x10 slower for HDD, requires x10 more disk space than jpg.")

    if not output_ext.isascii() or not output_ext.isalnum():
        io.log_err(f'Invalid output image extension: {output_ext!r}')
        return 1

    kwargs = {'pix_fmt': 'rgb24'}
    if fps != 0:
        kwargs.update ({'r':str(fps)})

    if output_ext == 'jpg':
        kwargs.update ({'q:v':'2'}) #highest quality for jpg

    stage = None
    published = False
    try:
        output_path.mkdir(exist_ok=True)
        stage = _make_output_stage(output_path)
        job = ffmpeg.input(str(input_file_path)).output(str(stage / f'%5d.{output_ext}'), **kwargs)
        subprocess.run(job.compile(cmd=['ffmpeg', '-nostdin', '-xerror']), check=True)

        frames = sorted(stage.iterdir(), key=lambda frame: (len(frame.stem), frame.name))
        if not frames or any(
            frame.name != f'{index:05d}.{output_ext}' or frame.is_symlink()
            or not frame.is_file() or frame.stat().st_size == 0
            for index, frame in enumerate(frames, 1)
        ):
            raise OSError('FFmpeg did not produce a nonempty, sequential frame set.')

        _publish_frames(frames, output_path, stage, '.' + output_ext.lower())
        published = True
        return 0
    except subprocess.CalledProcessError as error:
        io.log_err(f'FFmpeg failed to extract "{input_file_path}" (exit {error.returncode}).')
        return 1
    except OSError as error:
        io.log_err(f'Could not extract "{input_file_path}" to "{output_path}": {error}')
        return 1
    finally:
        if stage is not None:
            _clean_output_stage(stage, published)

def cut_video(input_file, from_time=None, to_time=None, audio_track_id=None, bitrate=None):
    source = Path(input_file)
    if source.suffix == '.*':
        source = pathex.get_first_file_by_stem(source.parent, source.stem)
    if source is None or not source.is_file():
        io.log_err("input_file not found.")
        return 1

    output = source.with_name(source.stem + "_cut" + source.suffix)
    if from_time is None:
        from_time = io.input_str("From time", "00:00:00.000")
    if to_time is None:
        to_time = io.input_str("To time", "00:00:00.000")
    if audio_track_id is None:
        audio_track_id = io.input_int("Specify audio track id.", 0)
    if bitrate is None:
        bitrate = max(1, io.input_int("Bitrate of output file in MB/s", 25))

    stage = None
    try:
        stage = _make_output_stage(output.parent)
        clip = stage / output.name
        streams = ffmpeg.input(str(source), ss=from_time, to=to_time)
        job = ffmpeg.output(streams['v:0'], streams[f'a:{audio_track_id}?'], str(clip),
                            **{'c:v': 'libx264', 'b:v': f'{bitrate}M', 'pix_fmt': 'yuv420p'})
        # A container with no frames may have a nonzero size and a successful exit.
        cmd = ['ffmpeg', '-nostdin', '-xerror', '-abort_on', 'empty_output_stream']
        subprocess.run(job.compile(cmd=cmd), check=True)
        if clip.stat().st_size == 0:
            raise OSError('FFmpeg produced an empty clip.')
        clip.replace(output)
        return 0
    except (OSError, subprocess.CalledProcessError) as error:
        io.log_err(f'Could not cut "{source}": {error}')
        return 1
    finally:
        if stage is not None:
            _clean_output_stage(stage)


def _frame_source(images, stage, **options):
    # image2pipe cannot separate concatenated TIFFs. Give image2 numbered files.
    if images and all(path.suffix.lower() in ('.tif', '.tiff') for path in images):
        inputs = stage / 'inputs'
        inputs.mkdir()
        for i, image in enumerate(images, 1):
            target = inputs / f'{i:06d}.tif'
            try:
                target.hardlink_to(image)
            except OSError:
                shutil.copyfile(image, target)
        return ffmpeg.input(str(inputs / '%06d.tif'), **options), ()
    # Short JPEG sequences may end before FFmpeg can identify the pipe format.
    if images and images[0].suffix.lower() in ('.jpg', '.jpeg'):
        options['vcodec'] = 'mjpeg'
    return ffmpeg.input('pipe:', format='image2pipe', **options), images


def _encode_frames(job, image_paths):
    with job.run_async(cmd=['ffmpeg', '-xerror'], pipe_stdin=True) as process:
        try:
            with process.stdin:
                for image_path in image_paths:
                    with open(image_path, 'rb') as image:
                        shutil.copyfileobj(image, process.stdin)
        except BrokenPipeError as error:
            raise OSError(f'FFmpeg stopped reading frames (exit {process.wait()}).') from error

    if process.returncode != 0:
        raise OSError(f'FFmpeg exited with status {process.returncode}.')


def denoise_image_sequence(input_dir, ext=None, factor=None):
    input_path = Path(input_dir)
    if not input_path.is_dir():
        io.log_err("input_dir not found.")
        return 1

    images = [Path(p) for p in pathex.get_image_paths(input_path)]
    if not images:
        io.log_err(f'No images in "{input_path}".')
        return 1
    suffix = images[0].suffix.lower()
    if any(path.suffix.lower() != suffix for path in images):
        io.log_err(f"All images in {input_path.name} should be with the same extension.")
        return 1
    if factor is None:
        factor = io.input_int("Denoise factor?", 7, add_info="1-20")
    factor = min(20, max(1, factor))

    stage = None
    published = False
    try:
        stage = _make_output_stage(input_path)
        options = {'q:v': '2'} if suffix in ('.jpg', '.jpeg') else {}
        source, piped = _frame_source(images, stage)
        job = (source.filter('hqdn3d', factor, factor, 5, 5)
               .output(str(stage / ('%06d' + suffix)), **options))
        _encode_frames(job, piped)
        frames = sorted(stage.glob('*' + suffix), key=lambda p: (len(p.stem), p.name))
        if len(frames) != len(images) or any(
            frame.name != f'{i:06d}{suffix}' or not frame.is_file() or frame.stat().st_size == 0
            for i, frame in enumerate(frames, 1)
        ):
            raise OSError("FFmpeg did not produce one frame per input image.")
        _replace_frames(zip(frames, images), images, stage)
        published = True
        return 0
    except OSError as error:
        io.log_err(f'Could not denoise "{input_path}": {error}')
        return 1
    finally:
        if stage is not None:
            _clean_output_stage(stage, published)


def video_from_sequence( input_dir, output_file, reference_file=None, ext=None, fps=None, bitrate=None, include_audio=False, lossless=None ):
    input_path = Path(input_dir)
    output_file_path = Path(output_file)
    reference_file_path = Path(reference_file) if reference_file is not None else None

    if not input_path.is_dir():
        io.log_err("input_dir not found.")
        return 1

    if output_file_path.is_dir():
        io.log_err(f'Output video path is a directory: "{output_file_path}"')
        return 1

    if ext is None:
        ext = io.input_str ("Input image format (extension)", "png")

    suffix = '.' + ext.strip().lower().removeprefix('.')
    # Keep the string sort order from pathex even on case-insensitive filesystems.
    images = map(Path, pathex.get_image_paths(input_path))
    input_image_paths = [p for p in images if p.suffix.lower() == suffix and p.is_file()]
    if not input_image_paths:
        io.log_err(f'No {suffix} images in "{input_path}".')
        return 1

    if lossless is None:
        lossless = io.input_bool ("Use lossless codec", False)

    video_id = None
    audio_id = None
    ref_in_a = None
    if reference_file_path is not None:
        if reference_file_path.suffix == '.*':
            reference_file_path = pathex.get_first_file_by_stem (reference_file_path.parent, reference_file_path.stem)
        else:
            if not reference_file_path.exists():
                reference_file_path = None

        if reference_file_path is None or not reference_file_path.is_file():
            io.log_err("reference_file not found.")
            return 1

        try:
            probe = ffmpeg.probe(str(reference_file_path))
        except ffmpeg.Error as error:
            detail = error.stderr.decode('utf-8', errors='replace').strip() if error.stderr else str(error)
            print(f'FFprobe failed for "{reference_file_path}":\n{detail}', file=sys.stderr)
            return 1
        except OSError as error:
            print(f'Could not run FFprobe for "{reference_file_path}": {error}', file=sys.stderr)
            return 1

        #getting first video and audio streams id with fps
        for stream in probe['streams']:
            if video_id is None and stream['codec_type'] == 'video':
                video_id = stream['index']
                # FFmpeg's base rate can be a multiple of the playback rate.
                average = stream.get('avg_frame_rate')
                try:
                    use_average = Fraction(average) > 0
                except (TypeError, ValueError, ZeroDivisionError):
                    use_average = False
                fps = average if use_average else stream['r_frame_rate']

            if audio_id is None and stream['codec_type'] == 'audio':
                audio_id = stream['index']

        if audio_id is not None:
            #has audio track
            ref_in_a = ffmpeg.input (str(reference_file_path))[str(audio_id)]

    if fps is None:
        #if fps not specified and not overwritten by reference-file
        fps = max (1, io.input_int ("Enter FPS", 25) )

    if not lossless and bitrate is None:
        bitrate = max (1, io.input_int ("Bitrate of output file in MB/s", 16) )

    output_kwargs = {}

    if lossless:
        output_kwargs.update ({"c:v": "libx264",
                               "crf": "0",
                               "pix_fmt": "yuv420p",
                              })
    else:
        output_kwargs.update ({"c:v": "libx264",
                               "b:v": "%dM" %(bitrate),
                               "pix_fmt": "yuv420p",
                              })

    if include_audio and ref_in_a is not None:
        output_kwargs.update ({"c:a": "aac",
                               "b:a": "192k",
                               "ar" : "48000",
                               "strict": "experimental"
                               })

    stage = None
    try:
        output_file_path.parent.mkdir(parents=True, exist_ok=True)
        stage = _make_output_stage(output_file_path.parent)
        staged_video = stage / output_file_path.name
        source, piped = _frame_source(input_image_paths, stage, r=fps)
        output_args = [source]
        if include_audio and ref_in_a is not None:
            output_args.append(ref_in_a)
        job = ffmpeg.output(*output_args, str(staged_video), **output_kwargs)

        _encode_frames(job, piped)
        if not staged_video.is_file() or staged_video.stat().st_size == 0:
            raise OSError('FFmpeg did not produce a nonempty video.')
        staged_video.replace(output_file_path)
        return 0
    except OSError as error:
        io.log_err(f'Could not encode "{output_file_path}": {error}')
        return 1
    finally:
        if stage is not None:
            _clean_output_stage(stage)
