# Serving `openai/gpt-oss-120b` on Arrhenius with vLLM

A step-by-step guide to going from a fresh KTH network connection to a running, queryable
`gpt-oss-120b` inference endpoint on NAISS's Arrhenius HPC system, using vLLM inside an Apptainer
container on a single 4x NVIDIA GH200 GPU node.

**Author:** Alexander Timsäter — KTH Royal Hacking Lab
**Supervisor:** Dr. Emre Süren — KTH Royal Hacking Lab

---

## Prerequisites

Before starting, make sure you have:

- A [SUPR](https://supr.naiss.se) account, membership in an active NAISS project with a GPU allocation
  on Arrhenius, and a personal Arrhenius login account with two-factor authentication configured.
  See [Requesting an account](https://hpc.pages.naiss.se/user-documentation/support-docs/arrhenius_hpc/login/requesting_account/)
  if you don't have one yet.
- A [Hugging Face](https://huggingface.co) account and an access token (created at
  [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), read access is enough).
- KTH network access, either on campus or via VPN (see Step 1).

---

## Step 1 — Connect to the KTH network

Arrhenius's login node is only reachable from the KTH network. If you're off campus, connect to the
KTH VPN first (Cisco AnyConnect-based "VPN to KTH" client on Windows, "KTH-LAN VPN" profile on
Linux/macOS). Setup instructions and downloads are on the
[KTH Intranet](https://intra.kth.se/en/it/arbeta-pa-distans/vpn/vpn-to-kth-for-kth-windows-1.788424);
if you get stuck, KTH IT support (`it-support@kth.se`) can help.

## Step 2 — Log in to Arrhenius

```bash
ssh <your-username>@login.hpc.arrhenius.naiss.se
```

You'll be prompted for your password, then your 2FA verification code. On success you'll land on a
login node (a CPU-type machine — it cannot run GPU workloads itself, it's only for editing files,
submitting jobs, and light building/testing).

## Step 3 — Find your project account string

```bash
projinfo
```

This lists every NAISS project/allocation you belong to. On Arrhenius, the account name you pass to
Slurm must end in `-gpu` to get GPU-partition access (e.g. `naiss20XX-Y-ZZZ-gpu`) — `projinfo` shows
you the exact string. Keep this handy; you'll need it in Step 6 and in the job script.

## Step 4 — Find your project storage

```bash
storagequota
```

This shows every project storage directory you have access to and how much of your quota is used.
Arrhenius project storage typically looks like `/nobackup/proj/disk/<project-directory>`, and often
has a matching `/nobackup/proj/flash/<project-directory>` (a smaller, faster tier — useful if your
team is already using it and there's room, otherwise `disk` is fine for this workload).

Look inside your project directory:

```bash
ls -la /nobackup/proj/disk/<project-directory>/
```

**Important:** the top level of the project directory is normally owned by root/the PI and is **not**
writable by regular project members — trying to `mkdir` directly there will fail with `Permission
denied`. What you actually want is your **personal** subdirectory, auto-created the first time you log
in and private to you by default:

```bash
ls -la /nobackup/proj/disk/<project-directory>/personal/
```

You should see a folder named after your username (e.g. `personal/<your-username>`). That's where the
container image and model cache will live. There's usually also a `shared/` folder, writable by the
whole project, if your team wants to build the container once and reuse it rather than every member
building their own copy.

## Step 5 — Get a Hugging Face token

Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and create a token with
read access (or reuse an existing one). You'll paste this into the job script in Step 7. Treat it like
a password — don't commit it to a public repo, and be aware that anywhere you save it in project
storage is potentially readable by other project members unless you restrict permissions.

## Step 6 — Build the container

Arrhenius GPU nodes use an **aarch64** architecture (NVIDIA GH200 = ARM Grace CPU + Hopper GPU) —
different from most x86_64 clusters. A container image built elsewhere (or for a different NAISS
system) will not run here and needs to be rebuilt. The easiest way is to build directly from vLLM's
official, multi-architecture Docker image — no Dockerfile, no compiling from source, Apptainer resolves
the correct architecture automatically when built on an aarch64 node:

```bash
# Book a short interactive GPU session just for the build
interactive -A <your-project>-gpu -p gpu -t 00:30:00 --gpus=1

# Once you land on a GPU node:
mkdir -p /nobackup/proj/disk/<project-directory>/personal/<your-username>/vllm
apptainer build /nobackup/proj/disk/<project-directory>/personal/<your-username>/vllm/vllm.sif \
  docker://vllm/vllm-openai:latest

exit   # leave the interactive session once the build finishes
```

This downloads and converts a multi-GB image, so it takes a few minutes. You only need to do this
once per container version.

## Step 7 — Pre-fetch the tokenizer vocab file

`gpt-oss` models use OpenAI's "harmony" chat format library, which needs a tiktoken vocabulary file
(`o200k_base.tiktoken`). By default it tries to download this at request time from
`openaipublic.blob.core.windows.net` — a different domain than Hugging Face, which may not be reachable
from compute nodes even if it is from the login node. Fetch it once, ahead of time, from the login
node:

```bash
mkdir -p /nobackup/proj/disk/<project-directory>/personal/<your-username>/tiktoken
wget https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken \
  -O /nobackup/proj/disk/<project-directory>/personal/<your-username>/tiktoken/o200k_base.tiktoken
```

Without this step, the server starts but every request fails with `error downloading or loading vocab
file`.

## Step 8 — Prepare the job script

Use [`serve_gpt_oss_template.slurm`](./serve_gpt_oss_template.slurm) (included alongside this guide) as
a starting point. Fill in the placeholders:

| Placeholder | Value | Where to find it |
|---|---|---|
| `<your-project>` (in `-A` and `interactive`) | your NAISS project ID | Step 3, `projinfo` |
| `<your-project-directory>` | your project's storage folder name | Step 4, `storagequota` |
| `<your-username>` | your Arrhenius username | your SSH login |
| `HUGGING_FACE_HUB_TOKEN` | your HF token | Step 5 |

The script requests one full GH200 node (`--exclusive`, `--gpus=4`) and runs `vllm serve` inside the
container you built in Step 6, tensor-parallel across all 4 GPUs. Comments in the script explain the
reasoning behind each non-obvious setting (the `--bind /nobackup:/nobackup` flag, `TIKTOKEN_ENCODINGS_BASE`,
etc.) — see the Troubleshooting section below for what happens if you skip them.

## Step 9 — Transfer the script to Arrhenius

From your own machine (not the login node):

```bash
rsync -av serve_gpt_oss_template.slurm <your-username>@login.hpc.arrhenius.naiss.se:/nobackup/proj/disk/<project-directory>/personal/<your-username>/
```

(`scp` works the same way if you prefer it.)

## Step 10 — Submit the job

Back on Arrhenius, from wherever you placed the script:

```bash
sbatch serve_gpt_oss_template.slurm
```

## Step 11 — Monitor startup

```bash
squeue -u <your-username>
```

Note the `NODELIST` column (e.g. `n123`) — that's the compute node your job landed on, and it changes
every time you resubmit. Watch the logs for progress:

```bash
tail -f vllm-out/vllm.out vllm-out/vllm.err
```

Loading a 120B-parameter MoE model across 4 GPUs takes a few minutes. You're waiting for a line like
`Uvicorn running on...`, `[launcher.py:46] Route: /inference/v1/generate, Methods: POST
` or `Application startup complete`.

## Step 12 — Tunnel to the serving node

Compute nodes aren't directly reachable from outside the cluster, so tunnel through the login node as a
jump host. From your own machine:

```bash
ssh -L 1377:<node-name>:1377 <your-username>@login.hpc.arrhenius.naiss.se
```

Use the node name from Step 11. Keep this terminal open — while it's connected, `http://localhost:1377`
on your machine forwards to the vLLM server on the compute node.

## Step 13 — Test it

In a separate terminal on your machine, with the tunnel still open:

```bash
curl http://localhost:1377/v1/models
```

You should see `gpt-oss-120b` (the `--served-model-name` from the script) listed. Then try an actual
generation:

```bash
curl http://localhost:1377/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-oss-120b",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "max_tokens": 50
  }'
```

A real completion back means the model is up and reachable end to end.

## Cleaning up

```bash
squeue -u <your-username>       # find the job ID
scancel <jobid>                 # stop it
```

Interactive sessions from Step 6 count against your allocation the same as batch jobs, so cancel them
when you're done rather than leaving them idle.

---

## Troubleshooting

These are real errors hit while building this workflow, kept here since they're easy to run into again.

**`mkdir: Permission denied` on the project directory root**
You tried to create a folder directly under `/nobackup/proj/disk/<project>/` instead of inside your
`personal/<username>/` subfolder. Only root/the PI can write at the project root.

**`FATAL: ... could not open image .../vllm.sif: ... no such file or directory`**
The container was never actually built (Step 6 was skipped, or the build failed partway and wasn't
retried). Check that `apptainer build` completed with `Build complete: <path>` before submitting a job
that depends on it.

**`OSError: [Errno 30] Read-only file system: '/nobackup'`**
Apptainer mounts `/nobackup` inside the container as read-only unless told otherwise. Add
`--bind /nobackup:/nobackup` to the `apptainer exec` call (already in the template script).

**`error downloading or loading vocab file` (HTTP 500 on every request)**
The server started fine but couldn't reach `openaipublic.blob.core.windows.net` from the compute node
to fetch the harmony tokenizer's vocab file at request time. Pre-fetch it once from the login node and
set `TIKTOKEN_ENCODINGS_BASE` (Step 7 / already in the template script).

**`curl: (7) Failed to connect ... Could not connect to server`**
Nothing is listening on your local tunnel port. Either the `ssh -L` session in Step 12 isn't currently
open/connected, or the job hasn't started serving yet — check with `lsof -iTCP:1377 -sTCP:LISTEN` on
your machine, and check the job logs on Arrhenius.

**`curl: (56) Recv failure: Connection reset by peer`**
The tunnel reached the node, but nothing valid answered — usually means you caught it mid-startup
(model still loading) or the job crashed. Check `squeue` and the job logs before assuming something is
broken.

---

## Files

- [`serve_gpt_oss_template.slurm`](./serve_gpt_oss_template.slurm) — the job script template referenced
  throughout this guide.
