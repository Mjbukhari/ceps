# Running the Y6 CEPS calculation on Unity, step by step

This folder runs the whole Y6 film calculation in one go. A small CPU job ("the driver") works out the certificate for
the 4,000-molecule film, decides which molecular pairs and molecules need TDDFT, and sends those calculations to GPU
jobs on its own. After each round it adds the results to the film and certifies it again. It stops when the
certificate reaches the target accuracy set in `settings.py`, or when the GPU-hour cap is used up. Everything is saved
as it goes, and a stopped run carries on where it left off.

Every command below is typed into the Terminal app on the Mac, except where it says "on Unity".

## 0. What you need

- A Unity account in a URI PI group that can use the `uri-gpu` partition. Unity's own help pages are at
  https://docs.unity.uri.edu.
- Your PI's work folder, which looks like `/work/pi_<name>`. You need about 60 GB free there.
- This folder as a zip file: `y6_unity_package.zip`.

## 1. Log in from the Mac (first time only)

1. In Chrome or Firefox (Safari may not save the file), sign in at https://account.unityhpc.org/panel/account.php.
   Under **SSH Keys**, press **+** to make a key. The private key downloads to your Mac.
2. Move the key into place and protect it:
   ```
   mv ~/Downloads/privkey.key ~/.ssh/unity-privkey.key
   chmod 600 ~/.ssh/unity-privkey.key
   ```
   If the download has another name, use that name in the first line.
3. Open `~/.ssh/config` in a text editor (for example `nano ~/.ssh/config`) and add the lines below. Your username is
   shown in the account portal and looks like `name_uri_edu`.
   ```
   Host unity
       HostName login.unityhpc.org
       User YOUR_USERNAME_uri_edu
       IdentityFile ~/.ssh/unity-privkey.key
       UseKeychain yes
       ForwardAgent yes
   ```
4. Log in:
   ```
   ssh unity
   ```
   Type `yes` the first time it asks.

## 2. Copy the folder to Unity

On the Mac, in the folder that holds the zip:
```
scp y6_unity_package.zip unity:/work/pi_NAME/
```
Then on Unity (`ssh unity`):
```
cd /work/pi_NAME
unzip y6_unity_package.zip
cd y6-unity
```

## 3. Install the software (once, about 10 minutes, on Unity)

```
bash setup_env.sh
```
It ends with "Setup finished".

## 4. Check the GPU code (about 15 minutes, on Unity)

```
sbatch gpu_test.sbatch
```
Wait until `squeue --me` no longer lists the job, then:
```
cat gpu_test_*.out
```
The last line should start with **PASS**. The line above it gives the time for one molecule on Unity's GPU. Kaggle's
T4 took about 730 s.

## 5. Start the full run (on Unity)

```
sbatch run_all.sbatch
```
You can log out now. The run keeps going and starts its own GPU jobs.

## 6. Follow it

On Unity, from the `y6-unity` folder:
```
squeue --me                 # the driver job and the GPU workers that are running
tail -n 20 results/driver.log
column -s, -t < results/timeline.csv | less -S
```
`driver.log` gets one line per round. It shows the GPU hours used, how many pairs and molecules have been
calculated, and the lowest state with its window.

## 7. If it stops early

If the driver job ends before the run is finished (for example at the 5-day limit or during maintenance), start it
again the same way:
```
sbatch run_all.sbatch
```
It keeps everything that is finished and carries on. To stop the run on purpose, use `scancel -u $USER`.

## 8. When it is finished

`results/driver.log` ends with a line that starts with "finished". The results are in one zip in the run folder:
`/work/pi_NAME/y6-unity/y6_results_<date>.zip`. Copy it to the Mac with:
```
scp unity:/work/pi_NAME/y6-unity/y6_results_*.zip .
```
It can be large (tens of GB), because it keeps every calculation in full.

## What is in the results

| Path | Content |
|---|---|
| `REPORT.md` | final windows of the lowest film states, why the run stopped |
| `timeline.csv` | one row per round: GPU hours, calculations done, energy and windows of each state |
| `rounds/round_XX.json` | the whole certificate of every round, what was picked and why, model check, site calibration |
| `raw/mono/`, `raw/dimer/` | every TDDFT calculation in full: geometry, MO coefficients and energies, density matrix, TDA amplitudes, excitation energies, oscillator strengths, transition dipoles, Mulliken and Löwdin charges, Löwdin transition charges and excitation charge changes, frontier orbital populations |
| `chk/` | PySCF checkpoint of every SCF |
| `logs/` | full PySCF output of every calculation |
| `processed/` | diabatized pair blocks, measured monomers, crystal recheck against the paper, model check of every measured element |
| `queue/done/` | one record per calculation with its run time and GPU |
| `MANIFEST.json` | every file with its size, checksum and what it holds |

## Settings worth knowing (in `settings.py`)

- `TARGET_WINDOW_MEV`, `N_TARGET_STATES`, `STOP_WINDOW`: the stopping rule. By default the run stops when the two
  lowest film states each have a rigorous residual window of 50 meV or less.
- `GPU_HOURS_CAP`: a safety cap, 50 GPU hours by default.
- `N_GPU_WORKERS`: GPU jobs at once, 12 by default. The `uri-gpu` partition allows 16 per PI group, shared with the
  rest of the group.
- `GPU_PARTITION`, `GPU_CONSTRAINT`: the default asks for A100 80 GB or H100 cards on `uri-gpu`.
