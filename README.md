# clear-my-ears

Strips sports commentary from a live audio/video feed and leaves everything else
(crowd, stadium, on-field sound) in place. Video is passed through untouched and
the cleaned audio is rejoined in sync.

## How it works

A small speech model (DeepFilterNet3, 48 kHz, runs on CPU) listens to the part of
the mix where broadcast commentary lives and estimates the announcer's voice.
That estimate is subtracted from the original. While the announcer is talking, the
gaps this leaves in the crowd are filled with matching noise and sudden bursts are
softened, so the background stays even. When nobody is talking, that smoothing does
nothing.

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

## Ways to hook it up

**0. The box's own sound output** (anything it plays, copy-protected or not: browser,
apps). Plug it into the TV over HDMI and run `clear-my-ears desktop`. See test 1 below.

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

- On/off while running: `pkill -USR1 -x clear-my-ears` (wire this to a button).
  `--off` starts switched off.
- What off means: with `stream`, untouched sound at the same delay, so sync never
  shifts. With `live`, a low-delay passthrough: samples are copied unchanged and
  arrive 30 ms sooner than when cleaning. `desktop` works like `live`. Both delays are printed at start-up;
  what remains is mostly sound card buffering, which `--buffer low` reduces.
- `--front`: surround sources whose announcer also bleeds into front left/right.
- `--dual`: stereo sources whose announcer is not panned to the middle.

## Hardware

Any small Linux PC with HDMI out. On the x86 machine this was developed on, the
engine uses about 9% of one core per stereo or 5.1 feed, so an Intel N100-class
mini PC has ample headroom. It has not been timed on a Raspberry Pi yet. For
hookup 2 add a USB audio interface with the inputs and outputs your TV and
speakers use (optical or analogue).

## Hardware tests

Run these in order; each one needs more equipment than the last. All of them can be
run over SSH. Write results down as you go (date, device, pass/fail, notes).

| # | Test | Extra equipment | Result |
|---|---|---|---|
| 1 | Clean whatever the mini PC plays | none | not run |
| 2 | Optical in and out, sound card alone | USB sound card with optical in/out | not run |
| 3 | Live audio loop from the TV | same as 2 | not run |
| 4 | Repeat on a Raspberry Pi 5 | Pi 5, power supply, cooler, SD card | not run |

### Test 1: whatever the mini PC plays

The program becomes the mini PC's sound output. A browser or app decrypts and plays the
game as usual; its sound is cleaned on the way to HDMI. Protected and unprotected
sources both work, because only finished sound is processed and video is not touched.

Connect the mini PC's HDMI to a spare TV input, log in to its desktop, and check that
an ordinary video has sound. Then run this as the same user, at the mini PC or over SSH:

```sh
sudo apt install pulseaudio-utils
clear-my-ears desktop --list    # the real outputs
clear-my-ears desktop           # clean what goes to the current output; Ctrl-C to stop
```

Play a game in the browser. From another terminal, switch cleaning off and on:

```sh
pkill -USR1 -x clear-my-ears
```

| Step | Pass |
|---|---|
| 1a. Unprotected video (YouTube game) | announcer gone or faint, crowd natural |
| 1b. Game from a subscription service | same as 1a |
| 1c. Switch off and on | no click; announcer returns, then goes |
| 1d. Full game | no dropouts, lag not distracting |
| 1e. Stop with Ctrl-C | sound returns to normal |

- Dropouts: try `--latency 60`. Too much lag: try `--latency 15`.
- Wrong output: pass a name from `--list` with `--output`.
- Turning the TV off can make the HDMI output disappear; the program then stops.
- Stereo only. Some services limit picture quality on Linux or do not support it; use
  test 3 for those.

**Speed.** `clear-my-ears stream game.mkv -o cleaned.mkv` on any recording ends with a
line such as `6.5x real time`. Pass: 2x or better.

### Test 2: sound card alone

Set the TV's optical output to PCM stereo. Connect TV optical out to the card's input,
and the card's optical out to the soundbar's optical in. Find the card number with
`arecord -l` and select the optical input (often "IEC958 In") in `alsamixer`, capture view.

```sh
arecord -D hw:1,0 -f S16_LE -r 48000 -c 2 -d 20 test.wav   # replace 1,0
aplay -D hw:1,0 test.wav
```

Pass: the recording plays back cleanly through the soundbar.

### Test 3: live loop

```sh
clear-my-ears devices
clear-my-ears live --input "USB" --output "USB"   # names from the list
```

Pass, over a full game: no regular clicks, no overrun message on exit, and a lag that is
not distracting. Regular clicks suggest the card is not following the TV's audio clock.
Switch with the command in test 1; off is the low-delay passthrough. Note both delays
printed at start-up, then try `--buffer low`.

### Test 4: Raspberry Pi 5

On 64-bit Raspberry Pi OS Lite, repeat the speed check in test 1 and then test 3. Afterwards run
`vcgencmd get_throttled`. Pass: 2x real time or better, and `throttled=0x0`.

## What has been verified

Automated tests (`pytest`) cover:

- the frame-by-frame model matches the original whole-file model
- commentary reduced by more than 20 dB and crowd level kept within 4 dB on test mixes
- video packets copied bit-for-bit; cleaned audio within 1 ms of its original position
  (MP4, Matroska and transport-stream outputs)
- `desktop` tried on real PipeWire and PulseAudio servers with a virtual output in
  place of HDMI: added delay about 90 ms cleaning, 60 ms passthrough (PipeWire); not yet
  run with a browser or a real HDMI output
- pipe in / pipe out, the `--play` hand-off and the on/off switch
- `live` passthrough returns the input samples unchanged and without the engine's
  delay, and switching does not click (simulated; not yet run on a sound card)

Not yet tried on real equipment: playback on a TV (`--play`), the `live` sound
card loop, and the capture-card recipe. The test mixes use a studio voice over
synthetic crowd noise, so real broadcasts still need a listening test.

## Credits

Speech model: [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)
(MIT / Apache-2.0), downloaded from its v0.5.6 tag and checksum-verified.
