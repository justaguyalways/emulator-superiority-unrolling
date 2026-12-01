# Why the wave amplitude of a unit-trained emulator stops decaying

FNO emulators of the explicit teacher (midway cohort, N = 1 and 5, three seeds, unit and varied training amplitudes).
A unit wave is rolled out for 400 steps; `lock.csv` records amplitude, mean offset, harmonics, the one-step gain of a
pure wave of the same amplitude, and the gain of the actual rolled-out state.

* All six unit-trained networks: gain of the rolled-out state 1.000000 at step 400, amplitude fixed at 0.9914 to 0.9989.
* All six networks trained on varied amplitudes: amplitude keeps decaying, 0.889 to 0.962 at step 400 (teacher 0.931).
* Unit-trained, N = 1, seed 2: the pure-wave gain stays below 1; the lock comes from a mean offset and harmonics of
  order 1e-4 to 6e-4 that the network itself adds.

```sh
python src/advection_lock.py
```
