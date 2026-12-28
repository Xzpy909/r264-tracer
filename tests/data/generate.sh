#!/bin/sh
# Makes the test streams in this directory from FFmpeg's synthetic sources,
# and the CRC-32 of every frame as decoded by FFmpeg.
# The random streams come from the test in src/random_syntax.rs
# instead, and those with several views or layers from other encoders, see below.
set -eu
cd "$(dirname "$0")"

encode() { # name, frames, source, qp, x264 options, profile, pixel format
    ffmpeg -v error -y -f lavfi -i "$3" -frames:v "$2" -pix_fmt "${7:-yuv420p}" \
        -c:v "${encoder:-libx264}" -profile:v "${6:-baseline}" -qp "$4" -x264-params "$5" \
        ${keep_messages--bsf:v filter_units=remove_types=6} -f h264 "$1.h264"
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
encode interlaced 8 "testsrc2=size=150x88:rate=10,tinterlace=interleave_top" 28 tff=1:slices=2:keyint=8:bframes=2:b-adapt=0:ref=2:partitions=all:direct=temporal high
encode interlaced-cavlc 6 "testsrc2=size=150x88:rate=10,tinterlace=interleave_top" 30 bff=1:bframes=1:b-adapt=0:cabac=0:8x8dct=1:direct=spatial high
encode high10-422 10 "testsrc2=size=150x88:rate=5,format=yuv422p10le,crop=150:87" 30 keyint=10:bframes=2:b-adapt=0:ref=2:slices=2:partitions=all:direct=spatial:weightp=2 high422 yuv422p10le
encode interlaced-422 6 "testsrc2=size=150x88:rate=10,tinterlace=interleave_top" 32 tff=1:bframes=1:b-adapt=0:cabac=0:8x8dct=1:direct=temporal high422 yuv422p
encode lossless 6 "testsrc2=size=70x54:rate=5" 0 keyint=6:bframes=2:b-adapt=0:ref=2:slices=2:partitions=all:direct=spatial:weightp=2 high444
encode lossless-high10-422 4 "testsrc2=size=64x56:rate=10,tinterlace=interleave_top" 0 tff=1:bframes=1:b-adapt=0:cabac=0:8x8dct=1:direct=temporal high444 yuv422p10le
encode high10-444 6 "testsrc2=size=150x88:rate=5,format=yuv444p10le,crop=149:87" 32 keyint=6:bframes=2:b-adapt=0:ref=2:slices=2:partitions=all:direct=spatial:weightp=2 high444 yuv444p10le
encode interlaced-444 6 "testsrc2=size=96x64:rate=10,tinterlace=interleave_top" 32 tff=1:bframes=1:b-adapt=0:cabac=0:8x8dct=1:direct=temporal high444 yuv444p
encoder=libx264rgb
encode rgb 4 "testsrc2=size=70x54:rate=5" 28 keyint=4:bframes=1:b-adapt=0:partitions=all high444 rgb24
encode lossless-rgb 3 "testsrc2=size=70x54:rate=5" 0 keyint=3:bframes=1:b-adapt=0:partitions=all high444 rgb24
encoder=libx264
# With recovery points in place of key frames.
keep_messages=
encode refresh 45 "testsrc2=size=64x48:rate=25" 32 intra-refresh=1:keyint=12:bframes=2:b-adapt=0:ref=3 main
unset keep_messages
encode display 2 "testsrc2=size=48x32:rate=5,setsar=40/33" 40 colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:fullrange=on main

# FFmpeg does not have the other views of 3D video either. The streams with two
# views come from the reference encoder JM 19.0 (`lencod` with
# encoder_stereo.cfg), and the checksums from its decoder (`ldecod` with
# `DecodeAllLayers=1`). The encoder has to count profiles 118 and 128 among the
# High profiles in `is_FREXT_profile`, or it writes invalid parameter sets. Both
# views are cut from the same picture, 10 samples apart:
#   testsrc2=size=144x64:rate=10,format=yuv420p,crop=96:64:8:0 (and 18:0)
# or, for the interlaced ones, `rate=20,tinterlace=interleave_top`. Settings:
#   views         FramesToBeEncoded=8 NumberBFrames=3 HierarchicalCoding=1
#                 NumberReferenceFrames=3
#   views-fields  FramesToBeEncoded=6 NumberBFrames=1 HierarchicalCoding=0
#                 NumberReferenceFrames=2 PicInterlace=1 SymbolMode=0
#                 WeightedBiprediction=2 DirectModeType=0
#   views-pairs   FramesToBeEncoded=6 NumberBFrames=0 HierarchicalCoding=0
#                 NumberReferenceFrames=2 MbInterlace=1 DirectModeType=0
#   views-planes         FramesToBeEncoded=5 NumberBFrames=1 HierarchicalCoding=0
#                        NumberReferenceFrames=3 SliceMode=1 SliceArgument=11
#   views-planes-fields  FramesToBeEncoded=4 NumberBFrames=1 HierarchicalCoding=0
#                        NumberReferenceFrames=2 PicInterlace=1 SliceMode=1
#                        SliceArgument=11 WeightedBiprediction=2
# and always SearchRange=16 LevelIDC=21. No encoder makes the last two, and no profile
# has them. They are three streams with YUVFormat=0 SymbolMode=0, of the planes of a
# 4:4:4 picture, whose slices were put together with their `colour_plane_id`, in the
# second one in random order. The checksums are of what JM makes of those three.

# The scalable streams come from the ITU's JSVM 9.19.15 (`H264AVCEncoderLibTestStatic`),
# and the checksums of their highest layer from its decoder. For fields that
# program needs some repairs: it leaves out the field flags of the slices of
# higher layers, scans their coefficients like those of frames, and writes both
# fields of the lowest layer before those of the others. The units were put in the
# right order afterwards. The pictures are, scaled to the size of each layer,
#   testsrc2=size=768x640:rate=50,noise=alls=6:allf=t,rotate=0.01*n:c=gray
#   mandelbrot=size=768x640:rate=50:start_scale=0.4:end_scale=0.1:end_pts=60,rotate=0.01*n:c=gray
# with `tinterlace=interleave_top` for the interlaced layers. The main settings:
#   layers-quality  96x64, GOPSize=4 CgsSnrRefinement=1 MGSVector0=4 MGSVector1=12
#                   QP=36 and 34, IntraPeriod=8, SymbolMode=0 and 1
#   layers-windows  64x96, 96x128 and 160x192, GOPSize=2 WeightedBiprediction=2
#                   QP=37, 35 and 33, SliceMode=1 SliceArgument=16 in the lowest,
#                   UseESS=2 with a window of 64x96 that moves, then UseESS=1
#                   with one of 120x160 at 14,24
#   layers-fields   80x96 and 160x192, GOPSize=2 QP=32 PAff=1, MbAff=1 in the
#                   lowest, WeightedPrediction=1 WeightedBiprediction=1 SliceSkip=1
#   layers-pairs    64x64 and 96x128, GOPSize=4 QP=38 MGSControl=2 SliceSkip=1,
#                   MbAff=1 in the higher layer

# The streams with rare features come from JM 19.0 again. The pictures are
#   testsrc2=size=96x64:rate=10
# or `rate=20,tinterlace=interleave_top` for -fields and -pairs. Settings besides those
# that turn everything unusual off:
#   switching         SPPicturePeriodicity=3 QPSPSlice=30 QPSP2Slice=28 SPSwitchPeriod=2
#                     SP2_FRAMES=1, between two streams made with SP_output=1 and QP 28
#                     and 34
#   switching-intra   the same with SI_FRAMES=1. That program does not use the
#                     macroblock type SI, so 70% of those with mb_type 1 got it
#                     afterwards, which changes nothing else in the syntax.
#   switching-pairs   SPPicturePeriodicity=2 QPSPSlice=26 MbInterlace=1
#                     RandomIntraMBRefresh=3 SliceMode=1 SliceArgument=10
#   partitions-fields PartitionMode=1 NumberBFrames=1 PicInterlace=1
#                     RandomIntraMBRefresh=4 SliceMode=1 SliceArgument=11
#   partitions-pairs  PartitionMode=1 NumberBFrames=1 MbInterlace=1
#                     RandomIntraMBRefresh=5 UseConstrainedIntraPred=1
#   planes            SeparateColourPlane=1 NumberBFrames=1 SliceMode=1
#                     SliceArgument=15 and scaling lists from q_matrix.cfg
#   planes-fields     three streams without chroma, NumberBFrames=1 PicInterlace=1
#                     SliceMode=1 SliceArgument=11 SymbolMode=0. Their slices were put
#                     together in random order, each with its `colour_plane_id`.
#   alpha-fields      two such streams, the second with 10 bits and without chroma,
#                     whose slices got `nal_unit_type` 19. -opacity has the checksums
#                     of its samples, plus 1 above 0, times 65535 / 1024.
# The checksums are those of JM's decoder after some repairs. In `itrans_sp_cr`, the two
# middle chroma DC coefficients are the wrong way around, as the official streams show.
# For SI macroblocks it does not read or use the prediction modes, takes the wrong
# quantizer to undo the scaling, and does not clear the coefficients of the one before.

for stream in *.h264; do
    case $stream in views* | layers* | switching* | partitions* | planes* | alpha*) continue ;; esac
    # FFmpeg has no slice groups. These checksums are of what OpenH264 makes of
    # the stream without its redundant slices.
    [ "$stream" = random-groups.h264 ] && continue
    # Without chroma in the stream, FFmpeg leaves some values in its planes.
    filter=null
    [ "$stream" = random-grey.h264 ] && filter=hue=s=0
    format=yuv420p
    case $stream in
    *high12-422*) format=yuv422p12le ;;
    *high14-444*) format=yuv444p14le ;;
    *high14*) format=yuv420p14le ;;
    *high10-444*) format=yuv444p10le ;;
    *444*) format=yuv444p ;;
    *rgb*) format=gbrp ;;
    *high10-422*) format=yuv422p10le ;;
    *422*) format=yuv422p ;;
    *high10*) format=yuv420p10le ;;
    # Any other would make it convert from full range.
    display*) format=yuvj420p ;;
    esac
    # The assembly code rounds large scaling factors differently.
    ffmpeg -v error -y -cpuflags 0 -i "$stream" -vf "$filter" -fps_mode passthrough -pix_fmt $format \
        -f framehash -hash crc32 - | grep -v '^#' | sed 's/.*, *//' >"${stream%.h264}.crc32"
done
