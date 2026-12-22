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

- On/off while running: `pkill -USR1 -x clear-my-ears` (wire this to a button).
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

## Hardware tests

Run these in order; each one needs more equipment than the last. All of them can be
run over SSH. Write results down as you go (date, device, pass/fail, notes).

| # | Test | Extra equipment | Result |
|---|---|---|---|
| 1 | Mini PC plays the game itself | none | not run |
| 2 | Optical in and out, sound card alone | USB sound card with optical in/out | not run |
| 3 | Live audio loop from the TV | same as 2 | not run |
| 4 | Repeat on a Raspberry Pi 5 | Pi 5, power supply, cooler, SD card | not run |

### Test 1: mini PC plays the game

The mini PC is the source, so there is nothing to capture. Use a recorded game or a
stream URL that plays without copy protection; `game.mkv` below stands for either.

**Connect.** Either works:

- Mini PC HDMI to a spare TV input, with the soundbar connected to the TV as usual.
  Start here: it does not depend on which ports the soundbar has.
- Mini PC HDMI to the soundbar's **HDMI IN**. A port marked ARC, eARC, "TV" or
  "HDMI OUT" takes sound from a TV and will not accept the mini PC.

**Prepare.** `sudo apt install mpv alsa-utils`. Showing video without a desktop needs
the desktop stopped and your user in the `video` and `audio` groups:

```sh
sudo usermod -aG video,audio $USER    # then log out and back in
sudo systemctl isolate multi-user.target   # stops the desktop until the next reboot
```

**1a. Sound reaches the soundbar.**

```sh
aplay -l                                          # find the HDMI card and device
speaker-test -D plughw:0,3 -c 2 -r 48000 -t wav   # replace 0,3; Ctrl-C to stop
```

Pass: you hear "front left", "front right". If silent, try the other HDMI devices.

**1b. Cleaned sound only.** Use the card and device from 1a.

```sh
clear-my-ears stream game.mkv -o - | mpv --no-video --audio-device=alsa/plughw:0,3 -
```

Pass: the announcer is gone or faint and the crowd still sounds natural. Listen for the
crowd thinning out while the announcer talks, and for leftover voice.

**1c. Compare on and off.** While 1b plays, from a second SSH session:

```sh
pkill -USR1 -x clear-my-ears
```

Pass: the announcer comes back, then goes again on the next press, without a click.
Note how long each change takes to be heard.

**1d. Picture and sound.**

```sh
clear-my-ears stream game.mkv -o - | mpv --vo=drm --audio-device=alsa/plughw:0,3 -
```

Pass: smooth picture, sound in sync, no dropouts for a full game. If the picture
stutters, `--vo=gpu --gpu-context=drm --hwdec=auto` uses the graphics chip instead.

**1e. Speed.** `clear-my-ears stream game.mkv -o cleaned.mkv` ends with a line such as
`6.5x real time`. Pass: 2x or better. Record the number to compare with the Pi.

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
Switch with the command in 1c; off is the low-delay passthrough. Note both delays
printed at start-up, then try `--buffer low`.

### Test 4: Raspberry Pi 5

On 64-bit Raspberry Pi OS Lite, repeat 1e and then 3. Afterwards run
`vcgencmd get_throttled`. Pass: 2x real time or better, and `throttled=0x0`.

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
