"""Keep the Mac usable while training: short bursts with rests between, full speed only when nobody has touched it for three minutes, a pause on battery."""
import re, subprocess, time, torch
last = time.time(); asked = 0.; away = False
def look():
    global asked, away
    while True:
        o = subprocess.run(["ioreg", "-r", "-k", "HIDIdleTime", "-d", "1"], capture_output=True, text=True).stdout; m = re.search(r'"HIDIdleTime" = (\d+)', o); away = bool(m) and int(m[1]) > 180e9; asked = time.time()
        if "Battery Power" not in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout: return
        time.sleep(30)
def breathe(rest=2.5):      # rest: how long to pause for each second of work
    global last
    if torch.cuda.is_available(): return      # a training machine, not somebody's Mac
    torch.mps.synchronize(); work = time.time() - last
    if time.time() - asked > 2: look()
    if not away: time.sleep(min(work, 1) * rest)
    last = time.time()
