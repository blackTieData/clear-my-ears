# clear-my-ears

Strips sports commentary from a live audio/video feed and leaves everything else
(crowd, stadium, on-field sound) in place. Video is passed through untouched and
the cleaned audio is rejoined in sync.

## How it works

A small speech model (DeepFilterNet3, 48 kHz, runs on CPU) listens to the part of
the mix where broadcast commentary lives and estimates the announcer's voice.
That estimate is subtracted from the original, so anything the model does not
call speech is left bit-for-bit alone.

| Source audio | What is searched for commentary | What is never touched |
|---|---|---|
| Surround (5.1, 7.1) | centre channel | left/right, surrounds, LFE |
| Stereo | the middle (L+R) | the stereo difference (L-R) |
| Mono | the channel | - |

The engine adds 40 ms of audio delay. Where the box also carries the video, the
audio keeps its original timestamps, so picture and sound stay aligned.

## Install

```sh
pip install -e ".[live]"        # drop [live] if you only use streams and files
sudo apt install libportaudio2  # only for `live`
clear-my-ears fetch-model       # optional: otherwise fetched on first run (8 MB)
```

## Three ways to hook it up

**1. The box plays the stream** (game available as a stream URL or file). The
simplest setup: plug the box into the TV over HDMI.

```sh
clear-my-ears stream https://example.com/game.m3u8 --play     # needs mpv or ffplay
clear-my-ears stream game.mkv -o game-no-commentary.mkv
```

**2. TV audio loop** (works with every source, including apps on the TV, cable
boxes and streaming sticks). The TV shows the picture; its optical or analogue
audio output goes into the box, and the box feeds the speakers or soundbar.

```sh
clear-my-ears devices
clear-my-ears live --input "USB Audio" --output "USB Audio"
```

The sound should arrive roughly 60-90 ms after the picture (an estimate, not yet
measured on a sound card). With the announcer gone
there are no lips to watch, so this is hard to notice. Set the TV's audio output
to PCM stereo.

**3. HDMI capture card** (sources without copy protection: PCs, consoles with
HDCP switched off). Copy-protected sources will not capture; use hookup 2.

```sh
ffmpeg -f v4l2 -input_format mjpeg -i /dev/video0 -f alsa -i hw:1 \
       -c:v copy -c:a pcm_s16le -f nut - | clear-my-ears stream - --play
```

## Controls

- On/off while running: `pkill -USR1 -f clear-my-ears` (wire this to a button).
  `--off` starts switched off.
- What off means: with `stream`, untouched sound at the same delay, so sync never
  shifts. With `live`, a low-delay passthrough: samples are copied unchanged and
  arrive 30 ms sooner than when cleaning. Both delays are printed at start-up;
  what remains is mostly sound card buffering, which `--buffer low` reduces.
- `--front`: surround sources whose announcer also bleeds into front left/right.
- `--dual`: stereo sources whose announcer is not panned to the middle.

## Hardware

Any small Linux PC with HDMI out. On the x86 machine this was developed on, the
engine uses about 9% of one core per stereo or 5.1 feed, so an Intel N100-class
mini PC has ample headroom. It has not been timed on a Raspberry Pi yet. For
hookup 2 add a USB audio interface with the inputs and outputs your TV and
speakers use (optical or analogue).

## What has been verified

Automated tests (`pytest`) cover:

- the frame-by-frame model matches the original whole-file model
- commentary reduced by more than 20 dB and crowd level kept within 4 dB on test mixes
- video packets copied bit-for-bit; cleaned audio within 1 ms of its original position
  (MP4, Matroska and transport-stream outputs)
- pipe in / pipe out, the `--play` hand-off and the on/off switch
- `live` passthrough returns the input samples unchanged and without the engine's
  delay, and switching does not click (simulated; not yet run on a sound card)

Not yet tried on real equipment: playback on a TV (`--play`), the `live` sound
card loop, and the capture-card recipe. The test mixes use a studio voice over
synthetic crowd noise, so real broadcasts still need a listening test.

## Credits

Speech model: [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)
(MIT / Apache-2.0), downloaded from its v0.5.6 tag and checksum-verified.
