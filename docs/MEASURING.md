# Measuring a pedal

Some effects are better built as a circuit model than as a neural capture:
wahs, filters, phasers, chorus, tremolo, rotary speakers, EQs. Their sound
lives in a few parts (a resonant filter, an LFO, a gain stage) and a model
of the circuit plays every setting with very little CPU. A neural capture
still wins for drives, fuzzes and amps, where the sound is in the way the
circuit distorts.

A circuit model built from a schematic is a good start, but it describes the
*design*. Your pedal is one *unit*: its parts have tolerances, its trimmers
were set by hand, and it may have been modified. So we work in two steps:

1. **Copy the circuit first.** Build the model from the schematic, with the
   schematic's part values.
2. **Let the real pedal correct it.** Reamp the pedal, measure what it
   actually does, and move the model's part values (within their tolerances)
   until the model's measurements match the pedal's.

This page covers step 2: how to measure a pedal well enough that the numbers
can correct a model. `parametric_nam/measure.py` does the work.

**Not for reverbs or delays.** The readings assume the pedal's output stops
when its input stops. A reverb or delay tail spills into the next section of
the test signal and fakes distortion, level changes and peaks. Use this kit for
the dry path of such a pedal only, and measure decay with impulse takes.

## What you need

The same reamp loop as an amp capture: an audio interface, a reamp box from
an interface output into the pedal, and the pedal's output back into an
interface input (an effect pedal's output is already at instrument level, so
no load box). Record at 48 kHz.

## 1. Make the test signal

```sh
python -m parametric_nam.measure signal --out test-signal.wav
```

About 30 seconds: silence (your noise floor), a sync blip, a slow sine sweep
(the frequency response), pink noise (the response under a full-range
signal), a 1 kHz tone in 6 dB steps from -48 to -6 dBFS (gain and distortion
against level), and a closing blip. `test-signal.json` next to it holds the
section times; keep the two together.

The sweep plays at -30 dBFS. A pedal with a strong resonant peak (a wah can
add more than 20 dB at its peak) can clip the interface on the way back; use
`--level -40` for those.

## 2. Record the takes

Play the file through the loop and record the return, starting the recording
before playback starts.

- **First, a bypass take.** The pedal switched off (or out of the loop if it
  has no true bypass). Every reading is the pedal *against this take*, so the
  loop's own latency, level and tone cancel out. Don't touch the interface's
  gain knobs after it.
- **Then one take per setting you care about.** For a wah: heel, quarter,
  half, three-quarters, toe. For a filter or EQ: each knob at its ends and
  middle, one knob at a time, the others at noon. Write down every setting;
  name each file after it (`heel.wav`, `q-max.wav`).
- **A bypass take at the end too**, if the session is long. If it doesn't
  match the first one, something in the loop moved.

## 3. Read the takes

```sh
python -m parametric_nam.measure analyze --signal test-signal.wav \
    --bypass bypass.wav heel.wav half.wav toe.wav --csv curves.csv
```

It checks the bypass take first and refuses to go on if the signal didn't
come back (a cable missing, the wrong input), because a bad bypass makes
every other number wrong. Then, per take:

| Reading | What it tells you |
|---|---|
| peak, -3 dB width, Q | where the pedal's resonance or boost sits and how sharp it is |
| level at 100 Hz, 1 kHz, 5 kHz | the overall tilt (bass cut, treble boost) |
| pink noise | the level change on a full-range signal, what your ears call louder or quieter |
| level steps | gain at each input level and THD: where the pedal starts to compress or clip |
| polarity | whether the pedal flips the signal, against bypass |

`--csv` writes every take's response curve (1/12 octave, 40 Hz to 12 kHz) so
you can plot them, or compare them with your model's curves at the same
settings.

## 4. Correct the model

Render your model at the same settings with the same test signal, read it
with the same tool, and compare. Change part values (or the range of a
pot's taper) to close the gap, one part at a time, and keep each change
inside that part's real tolerance: a fitted value far outside it usually
means the model's circuit is wrong, not the part.

Then listen. The numbers get the model close; a player's ears decide when
it's done. On our pedals the ear has caught things the curves didn't: a
level jump between settings, a sweep that felt uneven under the foot.

## Things that go wrong

- **Nothing came back.** The bypass check catches it. Check cables first.
- **A take clipped.** The report warns when a take reaches full scale. Lower
  `--level` and record again.
- **The latency moved between takes.** The report warns. Usually the
  interface was reset or the buffer size changed; record a new bypass.
- **The pedal is noisy or hums.** The silence at the start of the file is
  your noise floor; compare it with the pedal on and off.
- **Settings by eye.** A knob "at noon" is rarely at noon. Photograph the
  knobs for every take.
