#!/bin/sh
# Makes the test streams in this directory from FFmpeg's synthetic sources,
# and the CRC-32 of every frame as decoded by FFmpeg.
# The random streams come from the test in src/random_syntax.rs
# instead.
set -eu
cd "$(dirname "$0")"

encode() { # name, frames, source, qp, x264 options, profile, pixel format
    ffmpeg -v error -y -f lavfi -i "$3" -frames:v "$2" -pix_fmt "${7:-yuv420p}" \
        -c:v libx264 -profile:v "${6:-baseline}" -qp "$4" -x264-params "$5" \
        -bsf:v filter_units=remove_types=6 -f h264 "$1.h264"
}

encode slices 3 "testsrc2=size=150x86:rate=5" 24 keyint=1:slices=4
encode sliced-deblocking 2 "mandelbrot=size=208x112:rate=5:start_scale=0.5" 30 keyint=1:sliced-threads=1:threads=3
encode noise 2 "color=gray:size=64x48:rate=5,noise=alls=100:allf=t" 8 keyint=1:slice-max-mbs=5
encode inter 12 "testsrc2=size=150x86:rate=5" 28 keyint=6:min-keyint=6:scenecut=0:ref=3:slices=2:partitions=all:subme=8
encode main 12 "testsrc2=size=150x86:rate=5" 28 keyint=12:bframes=3:b-adapt=0:b-pyramid=normal:ref=3:slices=2:partitions=all:direct=temporal:weightp=2 main
encode main-cavlc 8 "testsrc2=size=150x86:rate=5" 30 bframes=2:b-adapt=0:cabac=0:direct=spatial:ref=2 main
encode high 12 "testsrc2=size=150x86:rate=5" 28 keyint=12:bframes=2:b-adapt=0:ref=2:8x8dct=1:partitions=all:cqm=jvt:direct=spatial high
encode high-cavlc 8 "testsrc2=size=150x86:rate=5" 30 bframes=1:b-adapt=0:cabac=0:8x8dct=1:partitions=all:direct=temporal high
encode high10 12 "testsrc2=size=150x86:rate=5" 28 keyint=12:bframes=2:b-adapt=0:ref=2:partitions=all:direct=temporal:weightp=2 high10 yuv420p10le

# The same video as a stream and in files, for tests/files.rs.
encode clip 18 "testsrc2=size=64x48:rate=5" 32 keyint=6:min-keyint=6:scenecut=0:bframes=2:b-adapt=0:ref=2 high
into() { # name, options
    name=$1
    shift
    ffmpeg -v error -y -f lavfi -i "testsrc2=size=64x48:rate=5" -frames:v 18 -pix_fmt yuv420p \
        -c:v libx264 -profile:v high -qp 32 \
        -x264-params keyint=6:min-keyint=6:scenecut=0:bframes=2:b-adapt=0:ref=2 \
        -fflags +bitexact -flags:v +bitexact "$@" "$name"
}
into clip.mp4
into clip-fragments.mp4 -movflags frag_keyframe+delay_moov+default_base_moof
into clip.mkv
into clip-live.mkv -live 1

for stream in *.h264; do
    # Without chroma in the stream, FFmpeg leaves some values in its planes.
    filter=null
    [ "$stream" = random-grey.h264 ] && filter=hue=s=0
    format=yuv420p
    case $stream in *high10*) format=yuv420p10le ;; esac
    # The assembly code rounds large scaling factors differently.
    ffmpeg -v error -y -cpuflags 0 -i "$stream" -vf "$filter" -fps_mode passthrough -pix_fmt $format \
        -f framehash -hash crc32 - | grep -v '^#' | sed 's/.*, *//' >"${stream%.h264}.crc32"
done
