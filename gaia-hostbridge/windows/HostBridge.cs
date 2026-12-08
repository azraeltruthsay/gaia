// gaia-hostbridge: the Windows half of GAIA's host bridge (bead 8xr4.2, epic 8xr4.28).
// Spec: knowledge/blueprints/HOST_BRIDGE.md. This helper is always the caller;
// nothing listens on Windows. Built with the .NET Framework 4 csc (C# 5) so it
// needs no runtime install: see build.ps1.
//
// Jobs:
//  - heartbeat every 15 s (POST /host/heartbeat)
//  - wake lock (ES_CONTINUOUS|ES_SYSTEM_REQUIRED) while GAIA needs the machine awake
//  - own idle sleep: sleep notice -> wait gpu_free -> verify vmwp GPU memory -> SetSuspendState
//  - PBT_APMSUSPEND -> "suspending", PBT_APMRESUMEAUTOMATIC -> "resumed"
//  - open requests and "GAIA unreachable" as tray balloon toasts
//  - Windows Update reboot-pending watch -> "update_pending"
//  - tray item "Sleep now (GAIA-safe)" for a graceful user-chosen sleep
//  It never blocks the person: Start > Sleep always works; the helper only warns.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;

namespace GaiaHostBridge
{
    static class Native
    {
        public const uint ES_CONTINUOUS = 0x80000000, ES_SYSTEM_REQUIRED = 0x00000001;
        public const int WM_POWERBROADCAST = 0x0218;
        public const int PBT_APMSUSPEND = 0x0004, PBT_APMRESUMESUSPEND = 0x0007, PBT_APMRESUMEAUTOMATIC = 0x0012;

        [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
        [DllImport("kernel32.dll")] public static extern uint GetTickCount();

        [StructLayout(LayoutKind.Sequential)] public struct LASTINPUTINFO { public uint cbSize; public uint dwTime; }
        [DllImport("user32.dll")] public static extern bool GetLastInputInfo(ref LASTINPUTINFO plii);

        [DllImport("powrprof.dll", SetLastError = true)] public static extern bool SetSuspendState(bool hibernate, bool forceCritical, bool disableWakeEvent);
        [DllImport("powrprof.dll")] public static extern bool GetPwrCapabilities(IntPtr caps);
        [DllImport("powrprof.dll")] public static extern uint PowerGetActiveScheme(IntPtr root, out IntPtr scheme);
        [DllImport("powrprof.dll")] public static extern uint PowerReadACValueIndex(IntPtr root, IntPtr scheme, ref Guid sub, ref Guid setting, out uint value);
        [DllImport("powrprof.dll")] public static extern uint PowerReadDCValueIndex(IntPtr root, IntPtr scheme, ref Guid sub, ref Guid setting, out uint value);
        [DllImport("kernel32.dll")] public static extern IntPtr LocalFree(IntPtr h);

        // PDH, for \GPU Process Memory(*)\Dedicated Usage (instance names repeat, so
        // PerformanceCounter by name can't sum them; the formatted array can).
        [DllImport("pdh.dll", CharSet = CharSet.Unicode)] public static extern uint PdhOpenQuery(string src, IntPtr user, out IntPtr query);
        [DllImport("pdh.dll", CharSet = CharSet.Unicode)] public static extern uint PdhAddEnglishCounter(IntPtr query, string path, IntPtr user, out IntPtr counter);
        [DllImport("pdh.dll")] public static extern uint PdhCollectQueryData(IntPtr query);
        [DllImport("pdh.dll", CharSet = CharSet.Unicode)] public static extern uint PdhGetFormattedCounterArray(IntPtr counter, uint fmt, ref uint bufSize, out uint count, IntPtr buf);
        [DllImport("pdh.dll")] public static extern uint PdhCloseQuery(IntPtr query);
        public const uint PDH_FMT_LARGE = 0x00000400, PDH_MORE_DATA = 0x800007D2;

        [StructLayout(LayoutKind.Sequential)] public struct LUID { public uint Low; public int High; }
        [StructLayout(LayoutKind.Sequential)] public struct TOKEN_PRIVILEGES { public uint Count; public LUID Luid; public uint Attr; }
        [DllImport("advapi32.dll", SetLastError = true)] public static extern bool OpenProcessToken(IntPtr proc, uint access, out IntPtr token);
        [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)] public static extern bool LookupPrivilegeValue(string sys, string name, out LUID luid);
        [DllImport("advapi32.dll", SetLastError = true)] public static extern bool AdjustTokenPrivileges(IntPtr token, bool disableAll, ref TOKEN_PRIVILEGES newState, uint len, IntPtr prev, IntPtr retLen);
        [DllImport("kernel32.dll")] public static extern IntPtr GetCurrentProcess();
        [DllImport("kernel32.dll")] public static extern bool CloseHandle(IntPtr h);

        public static void EnableShutdownPrivilege()
        {
            IntPtr tok;
            if (!OpenProcessToken(GetCurrentProcess(), 0x0020 | 0x0008, out tok)) return;
            try
            {
                TOKEN_PRIVILEGES tp = new TOKEN_PRIVILEGES();
                tp.Count = 1; tp.Attr = 0x2; // SE_PRIVILEGE_ENABLED
                if (LookupPrivilegeValue(null, "SeShutdownPrivilege", out tp.Luid))
                    AdjustTokenPrivileges(tok, false, ref tp, 0, IntPtr.Zero, IntPtr.Zero);
            }
            finally { CloseHandle(tok); }
        }
    }

    class Config
    {
        public string Url = "http://127.0.0.1:6410";
        public List<string> TokenFiles = new List<string>();
        public long VmwpThresholdMb = 700;   // idle CUDA contexts measured ~571 MB (2026-12-07)
        public int SleepDeadlineS = 600;
        public int UnreachableGraceS = 300;
        public bool IdleSleep = true;
        public bool DryRun = false;          // do everything except SetSuspendState
        public string Dir;

        public static Config Load()
        {
            Config c = new Config();
            c.Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "gaia-hostbridge");
            Directory.CreateDirectory(c.Dir);
            c.TokenFiles.Add(Path.Combine(c.Dir, "token"));
            // ~/.gaia/secrets is a symlink to an absolute path, which \\wsl.localhost can't follow:
            // read the real location first.
            c.TokenFiles.Add(@"\\wsl.localhost\archlinux\gaia\gaia-instance\secrets\host\host_bridge_token");
            c.TokenFiles.Add(@"\\wsl.localhost\archlinux\home\azrael\.gaia\secrets\host_bridge_token");
            string ini = Path.Combine(c.Dir, "hostbridge.ini");
            if (!File.Exists(ini)) return c;
            foreach (string raw in File.ReadAllLines(ini))
            {
                string line = raw.Trim();
                if (line.Length == 0 || line.StartsWith("#") || !line.Contains("=")) continue;
                string k = line.Substring(0, line.IndexOf('=')).Trim().ToLowerInvariant();
                string v = line.Substring(line.IndexOf('=') + 1).Trim();
                switch (k)
                {
                    case "url": c.Url = v.TrimEnd('/'); break;
                    case "token_file": c.TokenFiles.Insert(0, v); break;
                    case "vmwp_threshold_mb": c.VmwpThresholdMb = long.Parse(v); break;
                    case "sleep_deadline_s": c.SleepDeadlineS = int.Parse(v); break;
                    case "unreachable_grace_s": c.UnreachableGraceS = int.Parse(v); break;
                    case "idle_sleep": c.IdleSleep = v == "1" || v.ToLowerInvariant() == "on" || v.ToLowerInvariant() == "true"; break;
                    case "dry_run": c.DryRun = v == "1" || v.ToLowerInvariant() == "on" || v.ToLowerInvariant() == "true"; break;
                }
            }
            return c;
        }
    }

    static class Log
    {
        static string path; static readonly object gate = new object();
        public static void Init(string dir) { path = Path.Combine(dir, "hostbridge.log"); }
        public static void W(string fmt, params object[] a)
        {
            string line = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + "  " + (a.Length > 0 ? string.Format(fmt, a) : fmt);
            lock (gate)
            {
                try
                {
                    FileInfo fi = new FileInfo(path);
                    if (fi.Exists && fi.Length > 1024 * 1024) { File.Copy(path, path + ".1", true); File.Delete(path); }
                    File.AppendAllText(path, line + Environment.NewLine);
                }
                catch { }
            }
            Console.WriteLine(line);
        }
    }

    class Bridge
    {
        readonly Config cfg; readonly JavaScriptSerializer json = new JavaScriptSerializer();
        string token;
        public Bridge(Config c) { cfg = c; }

        string Token()
        {
            if (token != null) return token;
            foreach (string f in cfg.TokenFiles)
            {
                try { if (File.Exists(f)) { string t = File.ReadAllText(f).Trim(); if (t.Length > 0) return token = t; } }
                catch { }
            }
            return null;
        }

        // Returns parsed JSON (Dictionary) or throws WebException on transport failure.
        public Dictionary<string, object> Call(string method, string path, object body, bool auth, int timeoutMs)
        {
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(cfg.Url + path);
            req.Method = method; req.Timeout = timeoutMs; req.ReadWriteTimeout = timeoutMs;
            req.Proxy = null; req.KeepAlive = false;
            if (auth)
            {
                string t = Token();
                if (t == null) throw new InvalidOperationException("no host bridge token readable");
                req.Headers["X-Host-Bridge-Token"] = t;
            }
            if (body != null)
            {
                byte[] data = Encoding.UTF8.GetBytes(json.Serialize(body));
                req.ContentType = "application/json"; req.ContentLength = data.Length;
                using (Stream s = req.GetRequestStream()) s.Write(data, 0, data.Length);
            }
            try
            {
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                using (StreamReader r = new StreamReader(resp.GetResponseStream()))
                {
                    string txt = r.ReadToEnd();
                    return txt.Length == 0 ? new Dictionary<string, object>() : json.Deserialize<Dictionary<string, object>>(txt);
                }
            }
            catch (WebException e)
            {
                HttpWebResponse hr = e.Response as HttpWebResponse;
                if (hr != null && (int)hr.StatusCode == 401) token = null; // re-read next time
                if (hr != null) throw new BridgeHttpException((int)hr.StatusCode, path);
                throw;
            }
        }

        public Dictionary<string, object> Notice(string kind, string detail, int timeoutMs)
        {
            Dictionary<string, object> b = new Dictionary<string, object>();
            b["kind"] = kind; b["source"] = "gaia-hostbridge"; b["detail"] = detail ?? "";
            b["deadline_s"] = cfg.SleepDeadlineS;
            return Call("POST", "/host/notice", b, true, timeoutMs);
        }
    }

    class BridgeHttpException : Exception
    {
        public int Code;
        public BridgeHttpException(int code, string path) : base("HTTP " + code + " on " + path) { Code = code; }
    }

    static class Probe
    {
        static readonly Guid SUB_SLEEP = new Guid("238c9fa8-0aad-41ed-83f4-97be242c8f20");
        static readonly Guid STANDBYIDLE = new Guid("29f6c1db-86da-48c5-9fdb-f2b67b1f44da");

        public static int IdleSeconds()
        {
            Native.LASTINPUTINFO li = new Native.LASTINPUTINFO();
            li.cbSize = (uint)Marshal.SizeOf(li);
            if (!Native.GetLastInputInfo(ref li)) return 0;
            return (int)((Native.GetTickCount() - li.dwTime) / 1000);
        }

        public static bool OnBattery() { return SystemInformation.PowerStatus.PowerLineStatus == PowerLineStatus.Offline; }

        // Sleep-after timeout for the current power source, seconds; 0 = never.
        public static int SleepTimeoutS()
        {
            IntPtr scheme;
            if (Native.PowerGetActiveScheme(IntPtr.Zero, out scheme) != 0) return 0;
            try
            {
                Guid sub = SUB_SLEEP, set = STANDBYIDLE; uint v;
                uint rc = OnBattery() ? Native.PowerReadDCValueIndex(IntPtr.Zero, scheme, ref sub, ref set, out v)
                                      : Native.PowerReadACValueIndex(IntPtr.Zero, scheme, ref sub, ref set, out v);
                return rc == 0 ? (int)v : 0;
            }
            finally { Native.LocalFree(scheme); }
        }

        // SYSTEM_POWER_CAPABILITIES: SystemS3 at byte 5, AoAc (Modern Standby) at byte 20.
        public static string SleepMode()
        {
            IntPtr buf = Marshal.AllocHGlobal(128);
            try
            {
                for (int i = 0; i < 128; i++) Marshal.WriteByte(buf, i, 0);
                if (!Native.GetPwrCapabilities(buf)) return "unknown";
                if (Marshal.ReadByte(buf, 20) != 0) return "modern_standby";
                if (Marshal.ReadByte(buf, 5) != 0) return "s3";
                return "none";
            }
            finally { Marshal.FreeHGlobal(buf); }
        }

        public static bool UpdateRebootPending()
        {
            using (RegistryKey k = Registry.LocalMachine.OpenSubKey(@"SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired"))
                return k != null;
        }

        public static string ActiveHours()
        {
            try
            {
                using (RegistryKey k = Registry.LocalMachine.OpenSubKey(@"SOFTWARE\Microsoft\WindowsUpdate\UX\Settings"))
                {
                    if (k == null) return "?";
                    return string.Format("{0}:00-{1}:00", k.GetValue("ActiveHoursStart", "?"), k.GetValue("ActiveHoursEnd", "?"));
                }
            }
            catch { return "?"; }
        }

        // Sum of \GPU Process Memory(pid_<vmwp>_*)\Dedicated Usage over every vmwp, in MB; -1 if unreadable.
        public static long VmwpDedicatedMb()
        {
            HashSet<string> prefixes = new HashSet<string>();
            foreach (Process p in Process.GetProcessesByName("vmwp")) prefixes.Add("pid_" + p.Id + "_");
            if (prefixes.Count == 0) return 0;
            IntPtr q, c;
            if (Native.PdhOpenQuery(null, IntPtr.Zero, out q) != 0) return -1;
            try
            {
                if (Native.PdhAddEnglishCounter(q, @"\GPU Process Memory(*)\Dedicated Usage", IntPtr.Zero, out c) != 0) return -1;
                if (Native.PdhCollectQueryData(q) != 0) return -1;
                uint size = 0, count;
                uint rc = Native.PdhGetFormattedCounterArray(c, Native.PDH_FMT_LARGE, ref size, out count, IntPtr.Zero);
                if (rc != Native.PDH_MORE_DATA) return -1;
                IntPtr buf = Marshal.AllocHGlobal((int)size);
                try
                {
                    if (Native.PdhGetFormattedCounterArray(c, Native.PDH_FMT_LARGE, ref size, out count, buf) != 0) return -1;
                    long total = 0;
                    int stride = IntPtr.Size == 8 ? 24 : 16; // {LPWSTR name; {DWORD status; [pad]; LONGLONG value}}
                    int valOff = IntPtr.Size == 8 ? 16 : 8;
                    for (int i = 0; i < count; i++)
                    {
                        IntPtr item = new IntPtr(buf.ToInt64() + (long)i * stride);
                        string name = Marshal.PtrToStringUni(Marshal.ReadIntPtr(item));
                        if (name == null) continue;
                        foreach (string pre in prefixes)
                            if (name.StartsWith(pre)) { total += Marshal.ReadInt64(item, valOff); break; }
                    }
                    return total / (1024 * 1024);
                }
                finally { Marshal.FreeHGlobal(buf); }
            }
            finally { Native.PdhCloseQuery(q); }
        }
    }

    class Helper : Form
    {
        public const string Version = "0.1.0";
        public bool Drill, SleepNow;
        readonly Config cfg; readonly Bridge bridge;
        readonly NotifyIcon tray = new NotifyIcon();
        readonly ContextMenuStrip menu = new ContextMenuStrip();
        readonly ToolStripMenuItem statusItem, requestsItem;
        readonly string sleepMode;

        // shared state (worker thread writes, UI reads)
        volatile bool lockHeld, reachable, sleeping, stopping;
        DateTime lastContact = DateTime.MinValue;
        bool unreachableToasted;
        string lastError;
        DateTime nextIdleTry = DateTime.MinValue;
        DateTime lastUpdateNotice = DateTime.MinValue;
        bool lastUpdatePending;
        readonly HashSet<string> toastedRequests = new HashSet<string>();
        Dictionary<string, object> lastStatus;
        readonly AutoResetEvent wake = new AutoResetEvent(false);
        Thread worker;

        public Helper(Config c)
        {
            cfg = c; bridge = new Bridge(c);
            sleepMode = Probe.SleepMode();
            ShowInTaskbar = false; WindowState = FormWindowState.Minimized; FormBorderStyle = FormBorderStyle.FixedToolWindow;
            Opacity = 0; Text = "gaia-hostbridge";

            statusItem = new ToolStripMenuItem("GAIA: starting…"); statusItem.Enabled = false;
            requestsItem = new ToolStripMenuItem("No open requests"); requestsItem.Enabled = false;
            menu.Items.Add(statusItem);
            menu.Items.Add(requestsItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add("Sleep now (GAIA-safe)", null, delegate { ThreadPool.QueueUserWorkItem(delegate { GracefulSleep("tray: sleep now", false); }); });
            menu.Items.Add("Open log", null, delegate { try { Process.Start(Path.Combine(cfg.Dir, "hostbridge.log")); } catch { } });
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add("Exit", null, delegate { stopping = true; Close(); });
            tray.Icon = SystemIcons.Shield; tray.Text = "gaia-hostbridge"; tray.ContextMenuStrip = menu; tray.Visible = true;
        }

        protected override void OnShown(EventArgs e)
        {
            base.OnShown(e);
            Hide();
            Log.W("gaia-hostbridge {0} up{5}; url={1} sleep_mode={2} vmwp_threshold={3} MB dry_run={4}",
                  Version, cfg.Url, sleepMode, cfg.VmwpThresholdMb, cfg.DryRun, Drill ? " (DRILL)" : "");
            if (Drill || SleepNow)
            {
                // drill: full graceful path with dry_run forced (no suspend).
                // sleepnow: the tray's "Sleep now (GAIA-safe)", from the command line.
                if (Drill) cfg.DryRun = true;
                string why = Drill ? "drill" : "cli: sleep now";
                Thread t = new Thread(delegate () { GracefulSleep(why, false); BeginInvoke((MethodInvoker)delegate { Close(); }); });
                t.IsBackground = true; t.Start();
                return;
            }
            worker = new Thread(Loop); worker.IsBackground = true; worker.Name = "bridge"; worker.Start();
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            stopping = true; wake.Set();
            Native.SetThreadExecutionState(Native.ES_CONTINUOUS);
            tray.Visible = false;
            Log.W("gaia-hostbridge exiting");
            base.OnFormClosing(e);
        }

        // ── UI-thread helpers ──────────────────────────────────────────
        void SetLock(bool want, string why)
        {
            if (want == lockHeld) return;
            Invoke((MethodInvoker)delegate
            {
                Native.SetThreadExecutionState(want ? Native.ES_CONTINUOUS | Native.ES_SYSTEM_REQUIRED : Native.ES_CONTINUOUS);
            });
            lockHeld = want;
            Log.W("wake lock {0}: {1}", want ? "TAKEN" : "released", why);
        }

        void Toast(string title, string text, ToolTipIcon icon)
        {
            Log.W("toast: {0}: {1}", title, text);
            try { BeginInvoke((MethodInvoker)delegate { tray.ShowBalloonTip(10000, title, text, icon); }); } catch { }
        }

        void SetMenu(string status, string requests)
        {
            try
            {
                BeginInvoke((MethodInvoker)delegate
                {
                    statusItem.Text = status;
                    requestsItem.Text = requests;
                    string tip = "gaia-hostbridge: " + status;
                    tray.Text = tip.Length > 63 ? tip.Substring(0, 63) : tip;
                });
            }
            catch { }
        }

        // ── power broadcasts ───────────────────────────────────────────
        protected override void WndProc(ref Message m)
        {
            if (m.Msg == Native.WM_POWERBROADCAST)
            {
                int ev = m.WParam.ToInt32();
                if (ev == Native.PBT_APMSUSPEND)
                {
                    // ~2 s budget; the call blocks this handler on purpose so it goes out before the freeze.
                    try
                    {
                        Dictionary<string, object> r = bridge.Notice("suspending", sleeping ? "helper-initiated sleep" : "user/system sleep", 1500);
                        Log.W("suspending notice: {0}", Str(r, "reply"));
                    }
                    catch (Exception ex) { Log.W("suspending notice failed: {0}", ex.Message); }
                }
                else if (ev == Native.PBT_APMRESUMEAUTOMATIC)
                {
                    Log.W("resumed (PBT_APMRESUMEAUTOMATIC)");
                    ThreadPool.QueueUserWorkItem(delegate { SendResumed(); });
                }
                else if (ev == Native.PBT_APMRESUMESUSPEND)
                {
                    Log.W("user present after resume");
                }
            }
            base.WndProc(ref m);
        }

        void SendResumed()
        {
            // WSL and its network come back a few seconds after Windows does: retry for 3 minutes.
            for (int i = 0; i < 36 && !stopping; i++)
            {
                try
                {
                    Dictionary<string, object> r = bridge.Notice("resumed", "PBT_APMRESUMEAUTOMATIC", 5000);
                    Log.W("resumed notice: {0} (restoring {1})", Str(r, "reply"), Str(r, "restoring"));
                    wake.Set();
                    return;
                }
                catch (Exception ex) { if (i == 0) Log.W("resumed notice failed, retrying: {0}", ex.Message); }
                Thread.Sleep(5000);
            }
            Log.W("resumed notice never delivered");
        }

        // ── main loop ──────────────────────────────────────────────────
        void Loop()
        {
            while (!stopping)
            {
                try { Tick(); }
                catch (Exception ex) { Log.W("tick error: {0}", ex); }
                wake.WaitOne(15000);
            }
        }

        void Tick()
        {
            int idle = Probe.IdleSeconds();
            bool updPending = Probe.UpdateRebootPending();

            Dictionary<string, object> hb = new Dictionary<string, object>();
            hb["version"] = Version; hb["idle_s"] = idle; hb["on_battery"] = Probe.OnBattery();
            hb["sleep_mode"] = sleepMode; hb["update_reboot_pending"] = updPending; hb["wake_lock_held"] = lockHeld;
            hb["sleep_timeout_s"] = Probe.SleepTimeoutS();

            Dictionary<string, object> st;
            try
            {
                bridge.Call("POST", "/host/heartbeat", hb, true, 5000);
                st = bridge.Call("GET", "/host/status", null, false, 5000);
            }
            catch (Exception ex)
            {
                OnUnreachable(ex);
                return;
            }
            lastContact = DateTime.UtcNow;
            if (!reachable) Log.W("GAIA reachable");
            reachable = true; unreachableToasted = false; lastError = null;
            lastStatus = st;

            bool awake = Bool(st, "awake_required"), gpuFree = Bool(st, "gpu_free");
            // Hold the lock whenever an unannounced Windows sleep would catch live GPU work.
            SetLock(awake || !gpuFree, awake ? "GAIA holds/preparing" : (!gpuFree ? "GPU in use" : "GPU free, no holds"));

            ShowRequests(st);
            SetMenu(string.Format("GAIA gear {0}, gpu_free={1}, holds={2}", Str(st, "gear"), gpuFree, Count(st, "holds")),
                    Count(st, "requests") == 0 ? "No open requests" : Count(st, "requests") + " open request(s)");

            WatchUpdate(updPending);
            MaybeIdleSleep(idle, st);
        }

        void OnUnreachable(Exception ex)
        {
            if (reachable || lastError != ex.Message) Log.W("GAIA unreachable: {0}", ex.Message);
            lastError = ex.Message;
            reachable = false;
            double down = lastContact == DateTime.MinValue ? double.MaxValue : (DateTime.UtcNow - lastContact).TotalSeconds;
            if (down > cfg.UnreachableGraceS)
            {
                SetLock(false, "GAIA unreachable > " + cfg.UnreachableGraceS + " s");
                if (!unreachableToasted && lastContact != DateTime.MinValue)
                    Toast("GAIA unreachable", "No answer from " + cfg.Url + " for 5 minutes. Windows may sleep normally; still retrying.", ToolTipIcon.Warning);
                unreachableToasted = true;
            }
            SetMenu("GAIA unreachable", "");
        }

        void ShowRequests(Dictionary<string, object> st)
        {
            ArrayList reqs = st.ContainsKey("requests") ? st["requests"] as ArrayList : null;
            if (reqs == null) return;
            foreach (object o in reqs)
            {
                Dictionary<string, object> r = o as Dictionary<string, object>;
                if (r == null) continue;
                string key = Str(r, "id") + "#" + Str(r, "count");
                if (toastedRequests.Add(key))
                    Toast("GAIA asks: " + Str(r, "kind"), Str(r, "reason") + (Str(r, "by") != "" ? "  (from " + Str(r, "by") + ")" : ""), ToolTipIcon.Info);
            }
        }

        void WatchUpdate(bool pending)
        {
            bool due = pending && (!lastUpdatePending || (DateTime.UtcNow - lastUpdateNotice).TotalHours >= 24);
            lastUpdatePending = pending;
            if (!due) return;
            try
            {
                bridge.Notice("update_pending", "Windows Update reboot pending; active hours " + Probe.ActiveHours(), 5000);
                lastUpdateNotice = DateTime.UtcNow;
                Log.W("update_pending notice sent");
            }
            catch (Exception ex) { Log.W("update_pending notice failed: {0}", ex.Message); lastUpdatePending = false; }
        }

        void MaybeIdleSleep(int idle, Dictionary<string, object> st)
        {
            if (!cfg.IdleSleep || sleeping || DateTime.UtcNow < nextIdleTry) return;
            int timeout = Probe.SleepTimeoutS();
            if (timeout <= 0 || idle < timeout) return;      // Windows set to never sleep, or user active
            if (!lockHeld) return;                            // lock off: Windows' own idle sleep is safe and will act
            if (Count(st, "holds") > 0) return;               // GAIA asked to stay up; Windows stays up
            GracefulSleep("idle " + idle + " s >= " + timeout + " s", true);
        }

        // The graceful path: notice -> wait gpu_free -> verify vmwp -> suspend. Never forces.
        void GracefulSleep(string why, bool idleTriggered)
        {
            if (sleeping) return;
            sleeping = true;
            bool prepared = false;
            try
            {
                Log.W("graceful sleep: {0}", why);
                Dictionary<string, object> r = bridge.Notice("sleep", why, 10000);
                string reply = Str(r, "reply");
                prepared = true;
                if (reply == "not_yet" && Count(r, "holds") > 0)
                {
                    Log.W("not sleeping: holds: {0}", Str(r, "reason"));
                    if (!idleTriggered) Toast("GAIA asked to stay awake", Str(r, "reason") + "\nStart > Sleep still works if you need it.", ToolTipIcon.Warning);
                    prepared = false; // holds path doesn't start preparing
                    nextIdleTry = DateTime.UtcNow.AddMinutes(5);
                    return;
                }
                if (!idleTriggered) Toast("Putting GAIA to bed", "Releasing the GPU, then sleeping.", ToolTipIcon.Info);

                DateTime deadline = DateTime.UtcNow.AddSeconds(cfg.SleepDeadlineS);
                Stopwatch sw = Stopwatch.StartNew();
                bool free = reply == "ready";
                while (!free && DateTime.UtcNow < deadline && !stopping)
                {
                    Thread.Sleep(3000);
                    if (idleTriggered && Probe.IdleSeconds() < 30) { Log.W("user came back; abandoning idle sleep"); Cancel(); prepared = false; return; }
                    try { free = Bool(bridge.Call("GET", "/host/status", null, false, 5000), "gpu_free"); }
                    catch (Exception ex) { Log.W("status poll failed: {0}", ex.Message); }
                }
                if (!free)
                {
                    Log.W("gpu_free not reached within {0} s; not sleeping", cfg.SleepDeadlineS);
                    Cancel(); prepared = false;
                    Toast("Didn't sleep", "GAIA didn't release the GPU in time. Start > Sleep still works.", ToolTipIcon.Warning);
                    nextIdleTry = DateTime.UtcNow.AddSeconds(Math.Max(Probe.SleepTimeoutS(), 600));
                    return;
                }
                // gpu_free can flip before the driver hands the memory back: let vmwp settle (up to 60 s).
                long mb = Probe.VmwpDedicatedMb();
                Log.W("gpu_free after {0:N1} s; vmwp dedicated {1} MB (threshold {2})", sw.Elapsed.TotalSeconds, mb, cfg.VmwpThresholdMb);
                DateTime settle = DateTime.UtcNow.AddSeconds(60);
                while ((mb < 0 || mb > cfg.VmwpThresholdMb) && DateTime.UtcNow < settle && !stopping)
                {
                    Thread.Sleep(2000);
                    mb = Probe.VmwpDedicatedMb();
                }
                Log.W("vmwp settled at {0} MB after {1:N1} s", mb, sw.Elapsed.TotalSeconds);
                if (mb < 0 || mb > cfg.VmwpThresholdMb)
                {
                    Log.W("vmwp check failed; not sleeping");
                    Cancel(); prepared = false;
                    Toast("Didn't sleep", "GAIA says the GPU is free but WSL still holds " + mb + " MB. Start > Sleep still works.", ToolTipIcon.Warning);
                    nextIdleTry = DateTime.UtcNow.AddMinutes(30);
                    return;
                }
                if (idleTriggered && Probe.IdleSeconds() < 30) { Log.W("user came back; abandoning idle sleep"); Cancel(); prepared = false; return; }

                if (cfg.DryRun)
                {
                    Log.W("dry_run: would SetSuspendState now; sending resumed instead");
                    bridge.Notice("resumed", "dry run", 5000); prepared = false;
                    nextIdleTry = DateTime.UtcNow.AddMinutes(30);
                    return;
                }
                SetLock(false, "suspending");
                Native.EnableShutdownPrivilege();
                Log.W("SetSuspendState");
                if (!Native.SetSuspendState(false, false, false))
                {
                    Log.W("SetSuspendState failed: {0}", Marshal.GetLastWin32Error());
                    Cancel();
                }
                prepared = false; // after a real sleep, PBT_APMRESUMEAUTOMATIC sends "resumed"
                nextIdleTry = DateTime.UtcNow.AddMinutes(5);
            }
            catch (Exception ex)
            {
                Log.W("graceful sleep aborted: {0}", ex.Message);
                if (prepared) Cancel();
            }
            finally { sleeping = false; wake.Set(); }
        }

        void Cancel()
        {
            try { bridge.Call("POST", "/host/notice/cancel", new Dictionary<string, object>(), true, 5000); Log.W("notice cancelled; GAIA restoring gear"); }
            catch (Exception ex) { Log.W("cancel failed: {0}", ex.Message); }
        }

        // ── JSON helpers ───────────────────────────────────────────────
        static string Str(Dictionary<string, object> d, string k) { object v; return d != null && d.TryGetValue(k, out v) && v != null ? v.ToString() : ""; }
        static bool Bool(Dictionary<string, object> d, string k) { object v; return d != null && d.TryGetValue(k, out v) && v is bool && (bool)v; }
        static int Count(Dictionary<string, object> d, string k) { object v; ArrayList a; return d != null && d.TryGetValue(k, out v) && (a = v as ArrayList) != null ? a.Count : 0; }
    }

    static class Program
    {
        [STAThread]
        static int Main(string[] args)
        {
            Config cfg = Config.Load();
            Log.Init(cfg.Dir);

            // Diagnostics, for seats and people: `gaia-hostbridge.exe probe`
            if (args.Length > 0 && args[0] == "probe")
            {
                Console.WriteLine("sleep_mode         " + Probe.SleepMode());
                Console.WriteLine("sleep_timeout_s    " + Probe.SleepTimeoutS() + (Probe.OnBattery() ? " (DC)" : " (AC)"));
                Console.WriteLine("idle_s             " + Probe.IdleSeconds());
                Console.WriteLine("on_battery         " + Probe.OnBattery());
                Console.WriteLine("update_pending     " + Probe.UpdateRebootPending() + "  active hours " + Probe.ActiveHours());
                Console.WriteLine("vmwp_dedicated_mb  " + Probe.VmwpDedicatedMb());
                return 0;
            }

            // `drill`: one dry-run graceful sleep, then exit (runs beside the resident helper).
            if (args.Length > 0 && (args[0] == "drill" || args[0] == "sleepnow"))
            {
                Application.EnableVisualStyles();
                Helper h = new Helper(cfg); h.Drill = args[0] == "drill"; h.SleepNow = args[0] == "sleepnow";
                Application.Run(h);
                return 0;
            }

            bool created;
            using (Mutex m = new Mutex(true, @"Local\gaia-hostbridge", out created))
            {
                if (!created) { Log.W("already running; exiting"); return 1; }
                Application.EnableVisualStyles();
                Application.Run(new Helper(cfg));
            }
            return 0;
        }
    }
}
