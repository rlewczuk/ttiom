# Machine setup

One-time settings on the machine that runs the engine and the tests. Each needs root: the memlock limit (§ Locked-memory limit) also needs a fresh login session, and systemd-oomd (§ systemd-oomd) must be off for long test runs.

## Locked-memory limit (memlock)

The engine locks its Host Variants in RAM (`memory.lock_host_variants`, on by default): about 148 GB. `RLIMIT_MEMLOCK` must cover that, or the engine warns `memory_lock_failed` and runs unlocked (slower and less predictable, because the kernel may page the Host Variants out). The steps below set the limit to 160 GiB, which leaves some headroom.

Check the current limit, in KiB:

```
ulimit -l
```

### 1. Login sessions (PAM)

`/etc/security/limits.conf` and its drop-ins take the limit in KiB; 160 GiB is `167772160`. Replace `rlew` with the user that runs the engine:

```
sudo tee /etc/security/limits.d/90-ttiom-memlock.conf <<'EOF'
rlew  soft  memlock  167772160
rlew  hard  memlock  167772160
EOF
```

This applies to sessions that go through `pam_limits` (console and SSH logins, `sudo`, `su`, GDM).

### 2. systemd sessions

The desktop session, tmux started from it and `systemd --user` services can take their limit from systemd instead of PAM. Set the default for both the system and the user manager:

```
sudo mkdir -p /etc/systemd/system.conf.d /etc/systemd/user.conf.d
printf '[Manager]\nDefaultLimitMEMLOCK=160G\n' | sudo tee /etc/systemd/system.conf.d/90-memlock.conf
printf '[Manager]\nDefaultLimitMEMLOCK=160G\n' | sudo tee /etc/systemd/user.conf.d/90-memlock.conf
sudo systemctl daemon-reexec
```

### 3. Start new sessions

Existing shells keep the old limit. Log out and back in (or reboot). A running tmux server also keeps it: stop it with `tmux kill-server` and start tmux again from the new login.

### 4. Check

```
ulimit -l        # prints 167772160
```

Then start the engine (`scripts/device-run --device --ram -- build/ttiom …`, see `README.md` § Running the engine): its stderr no longer has `memory_lock_failed`, and `ttiom-eval`'s `summary.json` reports `host.memlock_ok: true`.

To undo, remove the three files above, run `sudo systemctl daemon-reexec` and log in again.

## systemd-oomd

systemd-oomd kills a whole user scope (the terminal or tmux session, with everything in it) when memory pressure stays over its limit. The `model` tests and the engine map and lock ~150 GB and fill the page cache, so under reclaim oomd can kill a long test run (`scripts/fullcheck full`) even though the kernel has memory to reclaim; the kernel's own OOM killer does not act. Turn it off:

```
sudo systemctl stop systemd-oomd.service systemd-oomd.socket
sudo systemctl disable systemd-oomd.service systemd-oomd.socket
```

Check:

```
systemctl is-enabled systemd-oomd.service   # prints disabled
systemctl is-active systemd-oomd.service    # prints inactive
```

To undo, `sudo systemctl enable --now systemd-oomd.service`.
