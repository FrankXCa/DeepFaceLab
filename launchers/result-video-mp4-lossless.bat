@echo off
rem result-video-mp4-lossless - create the result and its silent mask as a pair.
rem Both videos are encoded and checked before replacing existing files.
rem
rem Mapped command
rem   videoed video-from-sequence --input-dir "workspace\data_dst\merged" --mask-dir "workspace\data_dst\merged_mask" --output-file "workspace\result.mp4" --reference-file "workspace\data_dst.*" --include-audio --lossless
call "%~dp0dfl.bat" videoed video-from-sequence --input-dir "workspace\data_dst\merged" --mask-dir "workspace\data_dst\merged_mask" --output-file "workspace\result.mp4" --reference-file "workspace\data_dst.*" --include-audio --lossless
exit /b %ERRORLEVEL%
