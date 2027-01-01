if __name__ == "__main__":
    # P13-ENVREPORT-VERIFY: stdlib-only dispatch, deliberately placed BEFORE
    # any heavy import (multiprocessing, core.leras). The environment report
    # must stay reachable even when this interpreter is broken - that
    # breakage is what the report is for.
    import os as _os
    import sys as _sys

    _MERGER_OWNER_RUN_TOKEN_ENV = "DFL_MERGER_OWNER_RUN_TOKEN"
    _merger_owner_run_token = _os.environ.pop(
        _MERGER_OWNER_RUN_TOKEN_ENV, None)

    if _sys.argv[1:] == ["--menu"] and _merger_owner_run_token is None:
        from scripts import workflow_menu

        _sys.exit(workflow_menu.run())

    # Keep the command line, menu workflows and environment report on the same tools.
    _media = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "tools", "ffmpeg")
    if all(_os.path.isfile(_os.path.join(_media, name)) for name in ("ffmpeg.exe", "ffprobe.exe")):
        _os.environ["PATH"] = _media + _os.pathsep + _os.environ.get("PATH", "")

    if _sys.argv[1:2] == ["envreport"]:
        try:
            from scripts import envreport as _envreport

            _env_rc = _envreport.run(_sys.argv[1:])
        except Exception as _env_exc:  # noqa: BLE001
            print(f"envreport: {type(_env_exc).__name__}", file=_sys.stderr)
            _env_rc = 1
        _sys.exit(_env_rc)

    # Keep Torch's default account-named cache out of the working directory
    # even when Python falls back to it for temporary files.
    if not _os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        _os.environ["TORCHINDUCTOR_CACHE_DIR"] = _os.path.join(
            _os.path.dirname(_os.path.abspath(__file__)), ".cache", "torchinductor")

    # Fix for linux
    import multiprocessing
    multiprocessing.set_start_method("spawn")

    from core.leras import nn
    import os
    import sys
    import time
    import argparse

    from core import pathex
    from core import osex
    from pathlib import Path
    from core.interact import interact as io

    if sys.version_info[0] < 3 or (sys.version_info[0] == 3 and sys.version_info[1] < 11):
        raise Exception("This program requires at least Python 3.11")

    class fixPathAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, os.path.abspath(os.path.expanduser(values)))

    def parse_gpu_idxs(value):
        try:
            return [int(idx) for idx in value.split(',')]
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "expected comma-separated integer GPU indexes "
                "(for example: 0 or 0,1)"
            ) from exc

    def parse_worker_count(value):
        try:
            worker_count = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "worker count must be an integer"
            ) from exc
        if not 1 <= worker_count <= multiprocessing.cpu_count():
            raise argparse.ArgumentTypeError(
                "worker count must be between 1 and the available CPU count"
            )
        return worker_count

    def is_owner_run_token(value):
        return (type(value) is str and len(value) == 32 and
                all(ch in "0123456789abcdef" for ch in value))

    exit_code = 0
    
    parser = argparse.ArgumentParser(
        epilog="On Windows, run DeepFaceLab.bat without arguments to open the workflow menu.")
    subparsers = parser.add_subparsers()

    def process_extract(arguments):
        global exit_code
        osex.set_process_lowest_prio()
        from mainscripts import Extractor
        exit_code = Extractor.main(
                        detector                = arguments.detector,
                        input_path              = Path(arguments.input_dir),
                        output_path             = Path(arguments.output_dir),
                        output_debug            = arguments.output_debug,
                        manual_fix              = arguments.manual_fix,
                        manual_output_debug_fix = arguments.manual_output_debug_fix,
                        manual_window_size      = arguments.manual_window_size,
                        face_type               = arguments.face_type,
                        max_faces_from_image    = arguments.max_faces_from_image,
                        image_size              = arguments.image_size,
                        jpeg_quality            = arguments.jpeg_quality,
                        cpu_only                = arguments.cpu_only,
                        force_gpu_idxs          = [ int(x) for x in arguments.force_gpu_idxs.split(',') ] if arguments.force_gpu_idxs is not None else None,
                        gpu_worker_count        = arguments.gpu_worker_count,
                        final_worker_count      = arguments.final_worker_count,
                      ) or 0

    p = subparsers.add_parser( "extract", help="Extract the faces from a pictures.")
    p.add_argument('--detector', dest="detector", choices=['s3fd','manual'], default=None, help="Type of detector.")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="Input directory. A directory containing the files you wish to process.")
    p.add_argument('--output-dir', required=True, action=fixPathAction, dest="output_dir", help="Output directory. This is where the extracted files will be stored.")
    p.add_argument('--output-debug', action="store_true", dest="output_debug", default=None, help="Write debug images to <output-dir>_debug.")
    p.add_argument('--no-output-debug', action="store_false", dest="output_debug", default=None, help="Skip writing debug images to <output-dir>_debug.")
    p.add_argument('--face-type', dest="face_type", choices=['half_face', 'full_face', 'whole_face', 'head', 'mark_only'], default=None)
    p.add_argument('--max-faces-from-image', type=int, dest="max_faces_from_image", default=None, help="Max faces from image.")    
    p.add_argument('--image-size', type=int, dest="image_size", default=None, help="Output image size.")
    p.add_argument('--jpeg-quality', type=int, dest="jpeg_quality", default=None, help="Jpeg quality.")    
    p.add_argument('--manual-fix', action="store_true", dest="manual_fix", default=False, help="Enables manual extract only frames where faces were not recognized.")
    p.add_argument('--manual-output-debug-fix', action="store_true", dest="manual_output_debug_fix", default=False, help="Manually re-extract input frames whose debug images were deleted from <output-dir>_debug.")
    p.add_argument('--manual-window-size', type=int, dest="manual_window_size", default=1368, help="Manual fix window size. Default: 1368.")
    p.add_argument('--cpu-only', action="store_true", dest="cpu_only", default=False, help="Extract on CPU..")
    p.add_argument('--force-gpu-idxs', dest="force_gpu_idxs", default=None, help="Force to choose GPU indexes separated by comma.")
    p.add_argument('--gpu-worker-count', type=int, dest="gpu_worker_count", default=None, help="Number of parallel workers per GPU (default prompted, min 1).")
    p.add_argument('--final-worker-count', type=int, dest="final_worker_count", default=None, help="Number of CPU workers for final stage (default prompted).")

    p.set_defaults (func=process_extract)

    def process_sort(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import Sorter
        Sorter.main (input_path=Path(arguments.input_dir), sort_by_method=arguments.sort_by_method)

    p = subparsers.add_parser( "sort", help="Sort faces in a directory.")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="Input directory. A directory containing the files you wish to process.")
    p.add_argument('--by', dest="sort_by_method", default=None, choices=("blur", "motion-blur", "face-yaw", "face-pitch", "face-source-rect-size", "hist", "hist-dissim", "brightness", "hue", "black", "origname", "oneface", "final-by-blur", "final-by-size", "absdiff"), help="Method of sorting. 'origname' sort by original filename to recover original sequence." )
    p.set_defaults (func=process_sort)

    def process_util(arguments):
        global exit_code
        osex.set_process_lowest_prio()
        from mainscripts import Util

        if arguments.add_landmarks_debug_images:
            Util.add_landmarks_debug_images (input_path=arguments.input_dir)

        if arguments.recover_original_aligned_filename:
            if Util.recover_original_aligned_filename(arguments.input_dir):
                exit_code = 1
                return

        if arguments.save_faceset_metadata:
            if Util.save_faceset_metadata_folder(arguments.input_dir):
                exit_code = 1
                return

        if arguments.restore_faceset_metadata:
            if Util.restore_faceset_metadata_folder(arguments.input_dir):
                exit_code = 1
                return

        if arguments.pack_faceset:
            io.log_info ("Performing faceset packing...\r\n")
            from samplelib import PackedFaceset
            if PackedFaceset.pack(Path(arguments.input_dir)):
                exit_code = 1
                return

        if arguments.unpack_faceset:
            io.log_info ("Performing faceset unpacking...\r\n")
            from samplelib import PackedFaceset
            if PackedFaceset.unpack(Path(arguments.input_dir)):
                exit_code = 1
                return
            
        if arguments.export_faceset_mask:
            io.log_info ("Exporting faceset mask..\r\n")
            Util.export_faceset_mask( Path(arguments.input_dir) )

    p = subparsers.add_parser( "util", help="Utilities.")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="Input directory. A directory containing the files you wish to process.")
    p.add_argument('--add-landmarks-debug-images', action="store_true", dest="add_landmarks_debug_images", default=False, help="Add landmarks debug image for aligned faces.")
    p.add_argument('--recover-original-aligned-filename', action="store_true", dest="recover_original_aligned_filename", default=False, help="Recover original aligned filename.")
    p.add_argument('--save-faceset-metadata', action="store_true", dest="save_faceset_metadata", default=False, help="Save faceset metadata to file.")
    p.add_argument('--restore-faceset-metadata', action="store_true", dest="restore_faceset_metadata", default=False, help="Restore faceset metadata to file. Image filenames must be the same as used with save.")
    p.add_argument('--pack-faceset', action="store_true", dest="pack_faceset", default=False, help="")
    p.add_argument('--unpack-faceset', action="store_true", dest="unpack_faceset", default=False, help="")
    p.add_argument('--export-faceset-mask', action="store_true", dest="export_faceset_mask", default=False, help="")

    p.set_defaults (func=process_util)

    def process_train(arguments):
        global exit_code
        osex.set_process_lowest_prio()


        kwargs = {'model_class_name'         : arguments.model_name,
                  'saved_models_path'        : Path(arguments.model_dir),
                  'training_data_src_path'   : Path(arguments.training_data_src_dir),
                  'training_data_dst_path'   : Path(arguments.training_data_dst_dir),
                  'pretraining_data_path'    : Path(arguments.pretraining_data_dir) if arguments.pretraining_data_dir is not None else None,
                  'pretrained_model_path'    : Path(arguments.pretrained_model_dir) if arguments.pretrained_model_dir is not None else None,
                  'no_preview'               : arguments.no_preview,
                  'force_model_name'         : arguments.force_model_name,
                  'force_gpu_idxs'           : [ int(x) for x in arguments.force_gpu_idxs.split(',') ] if arguments.force_gpu_idxs is not None else None,
                  'cpu_only'                 : arguments.cpu_only,
                  'silent_start'             : arguments.silent_start,
                  'execute_programs'         : [ [int(x[0]), x[1] ] for x in arguments.execute_program ],
                  'debug'                    : arguments.debug,
                  }
        from mainscripts import Trainer
        exit_code = Trainer.main(**kwargs)

    p = subparsers.add_parser( "train", help="Trainer")
    p.add_argument('--training-data-src-dir', required=True, action=fixPathAction, dest="training_data_src_dir", help="Dir of extracted SRC faceset.")
    p.add_argument('--training-data-dst-dir', required=True, action=fixPathAction, dest="training_data_dst_dir", help="Dir of extracted DST faceset.")
    p.add_argument('--pretraining-data-dir', action=fixPathAction, dest="pretraining_data_dir", default=None, help="External user-supplied DFL faceset directory used when an applicable model's pretraining mode is enabled. Accepts top-level lowercase .jpg DFL faces or faceset.pak; every sample requires usable 68x2 face landmarks. No data is bundled or downloaded.")
    p.add_argument('--pretrained-model-dir', action=fixPathAction, dest="pretrained_model_dir", default=None, help="Optional dir of pretrain model files. (Currently only for Quick96).")
    p.add_argument('--model-dir', required=True, action=fixPathAction, dest="model_dir", help="Saved models dir.")
    p.add_argument('--model', required=True, dest="model_name", choices=pathex.get_all_dir_names_startswith ( Path(__file__).parent / 'models' , 'Model_'), help="Model class name.")
    p.add_argument('--debug', action="store_true", dest="debug", default=False, help="Debug samples.")
    p.add_argument('--no-preview', action="store_true", dest="no_preview", default=False, help="Disable preview window.")
    p.add_argument('--force-model-name', dest="force_model_name", default=None, help="Forcing to choose model name from model/ folder.")
    p.add_argument('--cpu-only', action="store_true", dest="cpu_only", default=False, help="Train on CPU.")
    p.add_argument('--force-gpu-idxs', dest="force_gpu_idxs", default=None, help="Force to choose GPU indexes separated by comma.")
    p.add_argument('--silent-start', action="store_true", dest="silent_start", default=False, help="Silent start. Automatically chooses Best GPU and last used model.")
    
    p.add_argument('--execute-program', dest="execute_program", default=[], action='append', nargs='+')
    p.set_defaults (func=process_train)
    
    def process_exportdfm(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import ExportDFM
        ExportDFM.main(model_class_name = arguments.model_name, saved_models_path = Path(arguments.model_dir))

    p = subparsers.add_parser( "exportdfm", help="Export model to use in DeepFaceLive.")
    p.add_argument('--model-dir', required=True, action=fixPathAction, dest="model_dir", help="Saved models dir.")
    p.add_argument('--model', required=True, dest="model_name", choices=pathex.get_all_dir_names_startswith ( Path(__file__).parent / 'models' , 'Model_'), help="Model class name.")
    p.set_defaults (func=process_exportdfm)

    def process_merge(arguments):
        global exit_code
        osex.set_process_lowest_prio()
        from mainscripts import Merger
        merger_status = Merger.main (
                            model_class_name       = arguments.model_name,
                            saved_models_path      = Path(arguments.model_dir),
                            force_model_name       = arguments.force_model_name,
                            input_path             = Path(arguments.input_dir),
                            output_path            = Path(arguments.output_dir),
                            output_mask_path       = Path(arguments.output_mask_dir),
                            aligned_path           = Path(arguments.aligned_dir) if arguments.aligned_dir is not None else None,
                            force_gpu_idxs         = arguments.force_gpu_idxs,
                            cpu_only               = arguments.cpu_only,
                            is_interactive         = (False if arguments.non_interactive else None),
                            subprocess_count       = arguments.worker_count,
                            owner_run_token        = (_merger_owner_run_token
                                                      if arguments.require_owner_run_token
                                                      else None))
        valid_merger_statuses = (0, 1, 2, 130)
        exit_code = (merger_status
                     if (type(merger_status) is int and
                         merger_status in valid_merger_statuses)
                     else 1)

    p = subparsers.add_parser( "merge", help="Merger")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="Input directory. A directory containing the files you wish to process.")
    p.add_argument('--output-dir', required=True, action=fixPathAction, dest="output_dir", help="Output directory. This is where the merged files will be stored.")
    p.add_argument('--output-mask-dir', required=True, action=fixPathAction, dest="output_mask_dir", help="Output mask directory. This is where the mask files will be stored.")
    p.add_argument('--aligned-dir', action=fixPathAction, dest="aligned_dir", default=None, help="Aligned directory. This is where the extracted of dst faces stored.")
    p.add_argument('--model-dir', required=True, action=fixPathAction, dest="model_dir", help="Model dir.")
    p.add_argument('--model', required=True, dest="model_name", choices=pathex.get_all_dir_names_startswith ( Path(__file__).parent / 'models' , 'Model_'), help="Model class name.")
    p.add_argument('--force-model-name', dest="force_model_name", default=None, help="Forcing to choose model name from model/ folder.")
    p.add_argument('--cpu-only', action="store_true", dest="cpu_only", default=False, help="Merge on CPU.")
    p.add_argument('--force-gpu-idxs', type=parse_gpu_idxs, dest="force_gpu_idxs", default=None, help="Force to choose GPU indexes separated by comma.")
    p.add_argument('--non-interactive', action="store_true", dest="non_interactive", default=False, help="Run the merger without the interactive UI prompt.")
    p.add_argument('--worker-count', type=parse_worker_count, dest="worker_count", default=None, help="Explicit merger worker count (1 through available CPU count).")
    p.add_argument('--require-owner-run-token', action="store_true", dest="require_owner_run_token", default=False, help="Require the case-bound merger owner token from the private child environment.")
    p.set_defaults(func=process_merge)

    videoed_parser = subparsers.add_parser( "videoed", help="Video processing.").add_subparsers()

    def process_videoed_extract_video(arguments):
        global exit_code
        osex.set_process_lowest_prio()
        from mainscripts import VideoEd
        exit_code = VideoEd.extract_video(
            arguments.input_file, arguments.output_dir, arguments.output_ext, arguments.fps)
    p = videoed_parser.add_parser( "extract-video", help="Extract images from video file.")
    p.add_argument('--input-file', required=True, action=fixPathAction, dest="input_file", help="Input file to be processed. Specify .*-extension to find first file.")
    p.add_argument('--output-dir', required=True, action=fixPathAction, dest="output_dir", help="Output directory. This is where the extracted images will be stored.")
    p.add_argument('--output-ext', dest="output_ext", default=None, help="Image format (extension) of output files.")
    p.add_argument('--fps', type=int, dest="fps", default=None, help="How many frames of every second of the video will be extracted. 0 - full fps.")
    p.set_defaults(func=process_videoed_extract_video)

    def process_videoed_cut_video(arguments):
        global exit_code
        osex.set_process_lowest_prio()
        from mainscripts import VideoEd
        exit_code = VideoEd.cut_video(
            arguments.input_file, arguments.from_time, arguments.to_time,
            arguments.audio_track_id, arguments.bitrate)
    p = videoed_parser.add_parser( "cut-video", help="Cut video file.")
    p.add_argument('--input-file', required=True, action=fixPathAction, dest="input_file", help="Input file to be processed. Specify .*-extension to find first file.")
    p.add_argument('--from-time', dest="from_time", default=None, help="From time, for example 00:00:00.000")
    p.add_argument('--to-time', dest="to_time", default=None, help="To time, for example 00:00:00.000")
    p.add_argument('--audio-track-id', type=int, dest="audio_track_id", default=None, help="Specify audio track id.")
    p.add_argument('--bitrate', type=int, dest="bitrate", default=None, help="Bitrate of output file in Megabits.")
    p.set_defaults(func=process_videoed_cut_video)

    def process_videoed_denoise_image_sequence(arguments):
        global exit_code
        osex.set_process_lowest_prio()
        from mainscripts import VideoEd
        exit_code = VideoEd.denoise_image_sequence(arguments.input_dir, factor=arguments.factor)
    p = videoed_parser.add_parser( "denoise-image-sequence", help="Denoise sequence of images, keeping sharp edges. Helps to remove pixel shake from the predicted face.")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="Input directory to be processed.")
    p.add_argument('--factor', type=int, dest="factor", default=None, help="Denoise factor (1-20).")
    p.set_defaults(func=process_videoed_denoise_image_sequence)

    def process_videoed_video_from_sequence(arguments):
        global exit_code
        osex.set_process_lowest_prio()
        from mainscripts import VideoEd
        exit_code = VideoEd.video_from_sequence(
            input_dir=arguments.input_dir,
            output_file=arguments.output_file,
            reference_file=arguments.reference_file,
            ext=arguments.ext,
            fps=arguments.fps,
            bitrate=arguments.bitrate,
            include_audio=arguments.include_audio,
            lossless=arguments.lossless,
            mask_dir=arguments.mask_dir)

    p = videoed_parser.add_parser( "video-from-sequence", help="Make video from image sequence.")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="Directory of input frames.")
    p.add_argument('--output-file', required=True, action=fixPathAction, dest="output_file", help="Output video file.")
    p.add_argument('--mask-dir', action=fixPathAction, help="Matching mask frames. Also write a silent video with _mask before the output extension.")
    p.add_argument('--reference-file', action=fixPathAction, dest="reference_file", help="Reference file used to determine proper FPS and transfer audio from it. Specify .*-extension to find first file.")
    p.add_argument('--ext', dest="ext", default='png', help="Image format (extension) of input files.")
    p.add_argument('--fps', type=int, dest="fps", default=None, help="FPS of output file. Overwritten by reference-file.")
    p.add_argument('--bitrate', type=int, dest="bitrate", default=None, help="Bitrate of output file in Megabits.")
    p.add_argument('--include-audio', action="store_true", dest="include_audio", default=False, help="Include audio from reference file.")
    p.add_argument('--lossless', action="store_true", dest="lossless", default=False, help="Encode H.264 at CRF 0 after conversion to YUV 4:2:0.")

    p.set_defaults(func=process_videoed_video_from_sequence)

    facesettool_parser = subparsers.add_parser( "facesettool", help="Faceset tools.").add_subparsers()

    def process_faceset_enhancer(arguments):
        global exit_code
        osex.set_process_lowest_prio()
        from mainscripts import FacesetEnhancer
        exit_code = FacesetEnhancer.process_folder(
            Path(arguments.input_dir), cpu_only=arguments.cpu_only,
            force_gpu_idxs=arguments.force_gpu_idxs) or 0

    p = facesettool_parser.add_parser ("enhance", help="Enhance details in DFL faceset.")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="Input directory of aligned faces.")
    p.add_argument('--cpu-only', action="store_true", dest="cpu_only", default=False, help="Process on CPU.")
    p.add_argument('--force-gpu-idxs', type=parse_gpu_idxs, dest="force_gpu_idxs", default=None, help="Force to choose GPU indexes separated by comma.")

    p.set_defaults(func=process_faceset_enhancer)
    
    
    p = facesettool_parser.add_parser ("resize", help="Resize DFL faceset.")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="Input directory of aligned faces.")

    def process_faceset_resizer(arguments):
        global exit_code
        osex.set_process_lowest_prio()
        from mainscripts import FacesetResizer
        exit_code = FacesetResizer.process_folder(Path(arguments.input_dir)) or 0
    p.set_defaults(func=process_faceset_resizer)

    if (Path(__file__).parent / "mainscripts" / "dev_misc.py").is_file():
        def process_dev_test(arguments):
            from mainscripts import dev_misc
            if not hasattr(dev_misc, "dev_gen_mask_files"):
                parser.error("The local dev_misc.py does not provide dev_gen_mask_files.")
            osex.set_process_lowest_prio()
            dev_misc.dev_gen_mask_files(arguments.input_dir)

        p = subparsers.add_parser("dev_test", help="Run the local mask generation tool.")
        p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")
        p.set_defaults(func=process_dev_test)

    # ========== XSeg
    xseg_parser = subparsers.add_parser( "xseg", help="XSeg tools.").add_subparsers()
    
    p = xseg_parser.add_parser( "editor", help="XSeg editor.")

    def process_xsegeditor(arguments):
        osex.set_process_lowest_prio()
        global exit_code
        try:
            from XSegEditor import XSegEditor
        except ModuleNotFoundError as error:
            if error.name != 'PyQt5':
                raise
            print('XSeg Editor requires PyQt5. Select a compatible GUI runtime '
                  '(for example, cpu-gui) and rerun.', file=sys.stderr)
            exit_code = 1
            return
        exit_code = XSegEditor.start (Path(arguments.input_dir))
        
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")

    p.set_defaults (func=process_xsegeditor)
  
    p = xseg_parser.add_parser("auto", help="Preview, apply and undo automatic masks.")
    p.add_argument("--input-dir", required=True, action=fixPathAction, dest="input_dir",
                   help="Folder of trusted, loose aligned .jpg faces.")
    p.add_argument("--status", action="store_true", help="Report review counts without opening the window.")

    def process_auto_masks(arguments):
        global exit_code
        import sqlite3
        from mainscripts.MaskReview import Folder, summary

        path = Path(arguments.input_dir)
        try:
            with Folder(path) as folder:
                if arguments.status:
                    print(summary(folder.scan()))
                    return
        except (OSError, ValueError, sqlite3.Error) as error:
            print(f"Auto masks: {error}", file=sys.stderr)
            exit_code = 1
            return
        try:
            from mainscripts import MaskReviewUI
        except ModuleNotFoundError as error:
            if error.name != "PyQt5":
                raise
            print("Auto masks requires a GUI runtime. Select cpu-gui or cuda-gui and rerun.", file=sys.stderr)
            exit_code = 1
            return
        exit_code = MaskReviewUI.start(path)

    p.set_defaults(func=process_auto_masks)

    p = xseg_parser.add_parser( "apply", help="Apply trained XSeg model to the extracted faces.")

    def process_xsegapply(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import XSegUtil
        XSegUtil.apply_xseg (Path(arguments.input_dir), Path(arguments.model_dir))
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")
    p.add_argument('--model-dir', required=True, action=fixPathAction, dest="model_dir")
    p.set_defaults (func=process_xsegapply)
    
    
    p = xseg_parser.add_parser( "remove", help="Remove applied XSeg masks from the extracted faces.")
    def process_xsegremove(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import XSegUtil
        XSegUtil.remove_xseg (Path(arguments.input_dir) )
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")
    p.set_defaults (func=process_xsegremove)
    
    
    p = xseg_parser.add_parser( "remove_labels", help="Remove XSeg labels from the extracted faces.")
    def process_xsegremovelabels(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import XSegUtil
        XSegUtil.remove_xseg_labels (Path(arguments.input_dir) )
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")
    p.set_defaults (func=process_xsegremovelabels)
    
    
    p = xseg_parser.add_parser( "fetch", help="Copies faces containing XSeg polygons in <input_dir>_xseg dir.")

    def process_xsegfetch(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import XSegUtil
        XSegUtil.fetch_xseg (Path(arguments.input_dir) )
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")
    p.set_defaults (func=process_xsegfetch)
    
    def bad_args(arguments):
        parser.print_help()
        exit(0)
    parser.set_defaults(func=bad_args)

    arguments = parser.parse_args()
    _requires_owner_run_token = getattr(
        arguments, "require_owner_run_token", False)
    if _requires_owner_run_token:
        if not is_owner_run_token(_merger_owner_run_token):
            parser.error(
                "the required merger owner token is missing or invalid")
    elif _merger_owner_run_token is not None:
        parser.error(
            "the merger owner token environment requires "
            "--require-owner-run-token")
    # Help and argument errors do not need a GPU or a writable driver cache.
    if arguments.func is not bad_args:
        nn.initialize_main_env()
    arguments.func(arguments)

    if exit_code == 0:
        print ("Done.")
        
    exit(exit_code)
    
'''
import code
code.interact(local=dict(globals(), **locals()))
'''
