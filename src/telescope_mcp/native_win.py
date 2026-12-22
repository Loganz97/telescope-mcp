"""Drives the Telescope app on a private Windows desktop. Imported only on Windows.

Nothing here can reach the user's screen: Telescope runs on a desktop of its own that is never
shown (no SwitchDesktop), with a private profile, so the user's own Telescope, settings and
library are never touched and the user may keep using Telescope meanwhile. Every click is a mouse
message posted to Telescope's window, which moves no pointer and takes no focus. The app is muted
only while it works and is frozen the rest of the time, so it can't be heard and the user's own
copy doesn't start muted. It is closed after a short idle time, when the server exits, and, by a
job object, if the server crashes.
"""

# ruff: noqa: RUF012  (ctypes structure tables are class lists by design)
from __future__ import annotations

import atexit
import contextlib
import ctypes
import os
import queue
import shutil
import struct
import threading
import time
import uuid
from collections.abc import Callable
from ctypes import wintypes as W
from pathlib import Path
from typing import Any

from . import TelescopeError, config, native

IDLE_SECONDS = 120
WM_CLOSE, WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP, BM_CLICK = 0x10, 0x200, 0x201, 0x202, 0xF5
MK_LBUTTON = 1

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
version_dll = ctypes.WinDLL("version", use_last_error=True)

WNDENUMPROC = ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
user32.EnumWindows.argtypes = [WNDENUMPROC, W.LPARAM]
user32.GetWindowThreadProcessId.argtypes = [W.HWND, ctypes.POINTER(W.DWORD)]
user32.GetWindowThreadProcessId.restype = W.DWORD
user32.IsWindowVisible.argtypes = [W.HWND]
user32.IsWindow.argtypes = [W.HWND]
user32.GetClassNameW.argtypes = [W.HWND, W.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.argtypes = [W.HWND, W.LPWSTR, ctypes.c_int]
user32.PostMessageW.argtypes = [W.HWND, W.UINT, W.WPARAM, W.LPARAM]
user32.ClientToScreen.argtypes = [W.HWND, ctypes.POINTER(W.POINT)]
user32.GetWindowRect.argtypes = [W.HWND, ctypes.POINTER(W.RECT)]
user32.SetWindowPos.argtypes = [W.HWND, W.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, W.UINT]  # fmt: skip
user32.CreateDesktopW.restype = W.HANDLE
user32.CreateDesktopW.argtypes = [W.LPCWSTR, W.LPCWSTR, ctypes.c_void_p, W.DWORD, W.DWORD,
                                  ctypes.c_void_p]  # fmt: skip
user32.CloseDesktop.argtypes = [W.HANDLE]
user32.SetThreadDesktop.argtypes = [W.HANDLE]
user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
kernel32.OpenProcess.restype = W.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    W.HANDLE,
    W.DWORD,
    W.LPWSTR,
    ctypes.POINTER(W.DWORD),
]
kernel32.CreateJobObjectW.restype = W.HANDLE
kernel32.CreateToolhelp32Snapshot.restype = W.HANDLE
kernel32.WaitForSingleObject.argtypes = [W.HANDLE, W.DWORD]
kernel32.CloseHandle.argtypes = [W.HANDLE]
kernel32.TerminateProcess.argtypes = [W.HANDLE, W.UINT]
kernel32.TerminateJobObject.argtypes = [W.HANDLE, W.UINT]
kernel32.ResumeThread.argtypes = [W.HANDLE]
ntdll = ctypes.WinDLL("ntdll")
ntdll.NtSuspendProcess.argtypes = [W.HANDLE]
ntdll.NtResumeProcess.argtypes = [W.HANDLE]
kernel32.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
kernel32.SetInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD]


class AppError(TelescopeError):
    pass


# ---------- finding and identifying the app ----------


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", W.DWORD), ("cntUsage", W.DWORD), ("th32ProcessID", W.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", W.DWORD),
                ("cntThreads", W.DWORD), ("th32ParentProcessID", W.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", W.DWORD),
                ("szExeFile", ctypes.c_wchar * 260)]  # fmt: skip


def telescope_pids() -> set[int]:
    snap = kernel32.CreateToolhelp32Snapshot(0x2, 0)
    pids: set[int] = set()
    entry = _PROCESSENTRY32W()
    entry.dwSize = ctypes.sizeof(entry)
    try:
        ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.szExeFile.lower() == "telescope.exe":
                pids.add(entry.th32ProcessID)
            ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snap)
    return pids


def _image_path(pid: int) -> Path | None:
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        size = W.DWORD(1024)
        buffer = ctypes.create_unicode_buffer(size.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return Path(buffer.value)
    finally:
        kernel32.CloseHandle(handle)
    return None


def running_app_paths() -> list[Path]:
    return [path for pid in telescope_pids() if (path := _image_path(pid))]


def _lnk_target(path: Path) -> Path | None:
    """The local target path of a Windows shortcut, read from its LinkInfo block."""
    try:
        data = path.read_bytes()
        if len(data) < 0x4C or data[:4] != b"\x4c\0\0\0":
            return None
        flags = struct.unpack_from("<I", data, 0x14)[0]
        offset = 0x4C
        if flags & 0x1:  # HasLinkTargetIDList
            offset += 2 + struct.unpack_from("<H", data, offset)[0]
        if not flags & 0x2:  # HasLinkInfo
            return None
        header = struct.unpack_from("<I", data, offset + 4)[0]
        if header >= 0x24:
            unicode_at = struct.unpack_from("<I", data, offset + 0x1C)[0]
            if unicode_at:
                start = offset + unicode_at
                end = data.index(b"\0\0", start)
                end += (end - start) & 1
                return Path(data[start:end].decode("utf-16-le"))
        local = struct.unpack_from("<I", data, offset + 0x10)[0]
        start = offset + local
        return Path(data[start : data.index(b"\0", start)].decode("mbcs", "replace"))
    except (OSError, ValueError, struct.error):
        return None


def shortcut_targets() -> list[Path]:
    found = []
    for base in (os.environ.get("APPDATA"), os.environ.get("ProgramData")):
        if not base:
            continue
        menu = Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        for depth in ("*.lnk", "*/*.lnk"):
            for link in menu.glob(depth):
                if "telescope" in link.stem.lower() and (target := _lnk_target(link)):
                    found.append(target)
    return found


def file_version(path: Path) -> str:
    size = version_dll.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return ""
    buffer = ctypes.create_string_buffer(size)
    if not version_dll.GetFileVersionInfoW(str(path), 0, size, buffer):
        return ""
    info = ctypes.c_void_p()
    length = W.UINT()
    if not version_dll.VerQueryValueW(buffer, "\\", ctypes.byref(info), ctypes.byref(length)):
        return ""
    ms, ls = struct.unpack_from("<II", ctypes.string_at(info.value, 16), 8)
    return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}"


def file_company(path: Path) -> str:
    """The company name in a program's version details."""
    size = version_dll.GetFileVersionInfoSizeW(str(path), None)
    buffer = ctypes.create_string_buffer(size or 1)
    if not size or not version_dll.GetFileVersionInfoW(str(path), 0, size, buffer):
        return ""
    info, length = ctypes.c_void_p(), W.UINT()
    found = ctypes.byref(info), ctypes.byref(length)
    if not version_dll.VerQueryValueW(buffer, "\\VarFileInfo\\Translation", *found):
        return ""
    language, codepage = struct.unpack("<HH", ctypes.string_at(info.value, 4))
    name = f"\\StringFileInfo\\{language:04x}{codepage:04x}\\CompanyName"
    if not version_dll.VerQueryValueW(buffer, name, *found):
        return ""
    return ctypes.wstring_at(info.value, length.value).rstrip("\0")


# ---------- processes, desktop and job ----------


class _STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("lpReserved", W.LPWSTR), ("lpDesktop", W.LPWSTR),
                ("lpTitle", W.LPWSTR), ("dwX", W.DWORD), ("dwY", W.DWORD), ("dwXSize", W.DWORD),
                ("dwYSize", W.DWORD), ("dwXCountChars", W.DWORD), ("dwYCountChars", W.DWORD),
                ("dwFillAttribute", W.DWORD), ("dwFlags", W.DWORD), ("wShowWindow", W.WORD),
                ("cbReserved2", W.WORD), ("lpReserved2", ctypes.c_void_p), ("hStdInput", W.HANDLE),
                ("hStdOutput", W.HANDLE), ("hStdError", W.HANDLE)]  # fmt: skip


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", W.HANDLE), ("hThread", W.HANDLE), ("dwProcessId", W.DWORD),
                ("dwThreadId", W.DWORD)]  # fmt: skip


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    class _Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", W.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", W.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", W.DWORD),
                    ("SchedulingClass", W.DWORD)]  # fmt: skip

    _fields_ = [("BasicLimitInformation", _Basic), ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]  # fmt: skip


def _kill_on_close_job() -> int:
    job = kernel32.CreateJobObjectW(None, None)
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    return job


def _spawn(exe: Path, desktop: str, env: dict[str, str], job: int) -> tuple[int, int]:
    si = _STARTUPINFOW()
    si.cb = ctypes.sizeof(si)
    si.lpDesktop = desktop
    pi = _PROCESS_INFORMATION()
    block = ctypes.create_unicode_buffer("\0".join(f"{k}={v}" for k, v in env.items()) + "\0\0")
    flags = (
        0x4 | 0x400 | 0x08000000
    )  # CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CREATE_NO_WINDOW
    if not kernel32.CreateProcessW(None, ctypes.create_unicode_buffer(f'"{exe}"'), None, None, False,
                                   flags, block, str(exe.parent), ctypes.byref(si), ctypes.byref(pi)):  # fmt: skip
        raise AppError(f"Couldn't start Telescope ({ctypes.get_last_error()}).")
    if not kernel32.AssignProcessToJobObject(job, pi.hProcess):
        # without the job, the app could outlive this server
        kernel32.TerminateProcess(pi.hProcess, 1)
        kernel32.CloseHandle(pi.hThread)
        kernel32.CloseHandle(pi.hProcess)
        raise AppError("Couldn't tie Telescope to this server, so it wasn't started.")
    kernel32.ResumeThread(pi.hThread)
    kernel32.CloseHandle(pi.hThread)
    return pi.hProcess, pi.dwProcessId


def _windows_of(pid: int, visible: bool = True) -> list[int]:
    """Top-level windows of a process on the calling thread's desktop."""
    found: list[int] = []

    def each(hwnd, _):
        owner = W.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and (not visible or user32.IsWindowVisible(hwnd)):
            found.append(hwnd)
        return True

    user32.EnumWindows(WNDENUMPROC(each), 0)
    return found


def _class_name(hwnd: int) -> str:
    buffer = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buffer, 256)
    return buffer.value


def _title(hwnd: int) -> str:
    buffer = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(hwnd, buffer, 256)
    return buffer.value


def _client_origin(hwnd: int) -> tuple[int, int]:
    point = W.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(point))
    return point.x, point.y


def _window_rect(hwnd: int) -> tuple[int, int, int, int]:
    rect = W.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect.left, rect.top, rect.right, rect.bottom


def _post_click(hwnd: int, x: int, y: int) -> None:
    """A whole click in one burst, so no real mouse position slips in between."""
    lp = (y << 16) | (x & 0xFFFF)
    user32.PostMessageW(hwnd, WM_MOUSEMOVE, 0, lp)
    user32.PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, lp)
    user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lp)


def wait_for(fn: Callable[[], Any], timeout: float, what: str, step: float = 0.1) -> Any:
    end = time.monotonic() + timeout
    while True:
        try:
            value = fn()
        except Exception:  # noqa: BLE001  the UI tree can be in flux
            value = None
        if value:
            return value
        if time.monotonic() > end:
            raise AppError(f"Telescope didn't respond in time ({what}).")
        time.sleep(step)


# ---------- the private profile ----------


def _profile(root: Path, work: Path) -> dict[str, str]:
    """A profile of our own, so the app keeps its settings and library apart from the user's."""
    for sub in ("Desktop", "Documents", "Downloads", "Music", "Pictures", "Videos",
                "AppData/Local/Temp", "AppData/Roaming/Telescope"):  # fmt: skip
        (root / sub).mkdir(parents=True, exist_ok=True)
    settings = root / "AppData" / "Roaming" / "AudioFolderManager"
    settings.mkdir(parents=True, exist_ok=True)
    folder = str(work).replace("&", "&amp;").replace('"', "&quot;")
    files = {
        "folders.xml": f'<Folders>\n  <Folder path="{folder}"/>\n</Folders>\n',
        "expanded_state.xml": f'<ExpandedState>\n  <Folder path="{folder}" expanded="0"/>\n</ExpandedState>\n',
        "collections.xml": '<Collections>\n  <Collection name="Favorites" isSpecial="1"/>\n</Collections>\n',
        "loosefiles.xml": "<LooseFiles/>\n",
    }
    for name, body in files.items():
        (settings / name).write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n\n' + body, encoding="utf-8"
        )
    if not (settings / "settings.xml").exists():
        (settings / "settings.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n\n<PROPERTIES>\n'
            '  <VALUE name="lastLocationType" val="allsounds"/>\n'
            '  <VALUE name="rememberWindowBounds" val="1"/>\n'
            '  <VALUE name="audioDriverType" val="Windows Audio"/>\n'
            '  <VALUE name="windowState" val="40 40 1400 800"/>\n</PROPERTIES>\n',
            encoding="utf-8",
        )
    env = dict(os.environ)
    env.update(USERPROFILE=str(root), APPDATA=str(root / "AppData" / "Roaming"),
               LOCALAPPDATA=str(root / "AppData" / "Local"), TEMP=str(root / "AppData" / "Local" / "Temp"),
               TMP=str(root / "AppData" / "Local" / "Temp"))  # fmt: skip
    return env


# ---------- the session ----------


class _Lock:
    """One app copy per user at a time, across server processes too."""

    def __init__(self, path: Path):
        self.path, self.file = path, None

    def acquire(self) -> None:
        import msvcrt

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "a+")  # noqa: SIM115
        try:
            msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            self.file.close()
            self.file = None
            raise AppError(
                "Telescope's tools are busy in another chat. Try again in a minute, or use "
                "edit_sound or make_variations."
            ) from error

    def release(self) -> None:
        if self.file:
            import msvcrt

            try:
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                self.file.close()
                self.file = None


class Session:
    """One hidden copy of Telescope, driven from a thread that lives on its private desktop."""

    _current: Session | None = None
    # Held for a whole pass and for closing, so nothing closes the app under a pass.
    in_use = threading.RLock()

    def __init__(self, exe: Path):
        self.exe = exe
        self.version = file_version(exe)
        self.home = config.data_dir() / "telescope-app"
        self.work = self.home / "work"
        self.lock = _Lock(self.home / "app.lock")
        self.jobs: queue.Queue = queue.Queue()
        self.thread: threading.Thread | None = None
        self.process = self.pid = self.job = self.desktop = 0
        self.idle: threading.Timer | None = None
        self.started = threading.Event()
        self.start_error: BaseException | None = None
        self.distance_on: bool | None = None
        self.frozen = False
        self.others: set[int] = set()  # Telescope copies that were open before ours was muted

    # The server calls these from any thread, holding `in_use`.

    @classmethod
    def get(cls) -> Session:
        if cls._current and cls._current.alive():
            return cls._current
        if cls._current:
            cls._current.close()  # the app went away by itself
        session = cls(native.find_app())
        session.start()
        cls._current = session
        return session

    def alive(self) -> bool:
        return bool(self.process) and kernel32.WaitForSingleObject(self.process, 0) == 0x102

    def start(self) -> None:
        self.lock.acquire()
        try:
            self.work.mkdir(parents=True, exist_ok=True)
            self._clear()
            env = _profile(self.home / "profile", self.work)
            name = f"telescope-mcp-{uuid.uuid4().hex[:8]}"
            self.desktop = user32.CreateDesktopW(name, None, None, 0, 0x10000000, None)
            if not self.desktop:
                raise AppError(f"Couldn't make a private desktop ({ctypes.get_last_error()}).")
            self.job = _kill_on_close_job()
            self.others = telescope_pids()
            self.process, self.pid = _spawn(self.exe, f"WinSta0\\{name}", env, self.job)
            self.thread = threading.Thread(target=self._serve, name="telescope-app", daemon=True)
            self.thread.start()
            self.started.wait(60)
            if self.start_error:
                raise self.start_error
            if not self.started.is_set():
                raise AppError("Telescope took too long to open.")
            self.freeze()
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def run_pass(
        self, source: Path, steps: list[Any], work: Path
    ) -> tuple[Path, list[dict | None]]:
        if self.idle:
            self.idle.cancel()
            self.idle = None
        done: queue.Queue = queue.Queue()
        try:
            self.thaw()
            self.jobs.put((self._pass, (source, steps, work), done))
            try:
                ok, value = done.get(timeout=120)
            except queue.Empty:
                raise AppError(
                    "Telescope stopped responding, so it was closed. Try again."
                ) from None
            if not ok:
                raise value
            self.freeze()
            self._clear()  # the edits are undone, so the app is finished with its copies
        except BaseException:
            self.close()  # start clean next time
            raise
        self.idle = threading.Timer(IDLE_SECONDS, self._close_if_idle)
        self.idle.daemon = True
        self.idle.start()
        return value

    def _clear(self) -> None:
        """Delete the copies of sounds that we and the app made in our own folders."""
        temp = self.home / "profile" / "Documents" / "Telescope" / "Temp"
        for old in [*self.work.glob("*"), *temp.glob("telescope_edit_*.wav")]:
            with contextlib.suppress(OSError):
                old.unlink()

    def _close_if_idle(self) -> None:
        with Session.in_use:
            if self.idle is threading.current_thread():  # no pass has started since
                self.close()

    def thaw(self) -> None:
        """Mute the app, then let it run."""
        from . import native_audio

        if self.frozen:
            self.others = telescope_pids() - {self.pid}
            native_audio.mute(self.pid)
            ntdll.NtResumeProcess(self.process)
            self.frozen = False

    def freeze(self) -> None:
        """Pause the whole app, then undo the mute. A paused app can't play anything, and Windows
        would otherwise start the user's next Telescope muted too."""
        from . import native_audio

        if not self.frozen:
            if ntdll.NtSuspendProcess(self.process) < 0:
                raise AppError("Couldn't pause Telescope between edits.")
            self.frozen = True
        native_audio.unmute(self.pid)
        for pid in telescope_pids() - self.others - {self.pid}:
            native_audio.unmute(pid)  # opened during a pass, so it started with our mute

    def close(self) -> None:
        if self.idle:
            self.idle.cancel()
        atexit.unregister(self.close)
        if self.alive():
            with contextlib.suppress(Exception):
                self.freeze()  # its settings and library are its own, so nothing needs saving
        if self.job:
            kernel32.TerminateJobObject(self.job, 0)
            kernel32.CloseHandle(self.job)
            self.job = 0
        if self.thread:
            self.jobs.put(None)
            self.thread.join(5)
        if self.process:
            kernel32.WaitForSingleObject(self.process, 5000)
            kernel32.CloseHandle(self.process)
            self.process = 0
            self._clear()
        if self.desktop:
            user32.CloseDesktop(self.desktop)
            self.desktop = 0
        self.lock.release()
        if Session._current is self:
            Session._current = None

    # Everything below runs on the private desktop's thread.

    def _serve(self) -> None:
        try:
            if not user32.SetThreadDesktop(self.desktop):
                raise AppError(f"Couldn't use the private desktop ({ctypes.get_last_error()}).")
            user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
            import comtypes

            comtypes.CoInitializeEx(comtypes.COINIT_APARTMENTTHREADED)
            self.ui = _UI(self)
            self.ui.open()
        except BaseException as error:  # noqa: BLE001
            self.start_error = error if isinstance(error, TelescopeError) else AppError(
                f"Couldn't open Telescope out of sight: {error}")  # fmt: skip
            self.started.set()
            return
        self.started.set()
        while (job := self.jobs.get()) is not None:
            function, args, done = job
            try:
                done.put((True, function(*args)))
            except BaseException as error:  # noqa: BLE001
                if not isinstance(error, TelescopeError):
                    error = AppError(f"Telescope's tools failed: {error}")
                done.put((False, error))

    def _pass(self, source: Path, steps: list[Any], work: Path):
        return self.ui.run_pass(source, steps, work)


class _UI:
    """The app's controls, through UI Automation (read) and posted mouse messages (act)."""

    def __init__(self, session: Session):
        import comtypes.client

        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen import UIAutomationClient as U

        self.U = U
        self.uia = comtypes.client.CreateObject(U.CUIAutomation, interface=U.IUIAutomation)
        self.s = session
        self.hwnd = 0
        self.root = None
        self.last_click: tuple = (None, 0.0)
        self.muted: list = []

    # --- reading ---

    def find(self, root, name, control=None):
        U, uia = self.U, self.uia
        condition = uia.CreatePropertyCondition(U.UIA_NamePropertyId, name)
        if control is not None:
            condition = uia.CreateAndCondition(
                condition, uia.CreatePropertyCondition(U.UIA_ControlTypePropertyId, control)
            )
        return root.FindFirst(U.TreeScope_Descendants, condition)

    def find_all(self, root, control, scope=None):
        U = self.U
        found = root.FindAll(
            scope or U.TreeScope_Descendants,
            self.uia.CreatePropertyCondition(U.UIA_ControlTypePropertyId, control),
        )
        return [found.GetElement(i) for i in range(found.Length)]

    def walk(self, element, depth=0):
        walker = self.uia.RawViewWalker
        yield element
        if depth < 12:
            child = walker.GetFirstChildElement(element)
            while child:
                yield from self.walk(child, depth + 1)
                child = walker.GetNextSiblingElement(child)

    def pattern(self, element, pattern_id, interface):
        found = element.GetCurrentPattern(pattern_id)
        if not found:
            raise AppError(f"Telescope's {element.CurrentName or 'control'} can't be read.")
        return found.QueryInterface(interface)

    def range_of(self, element):
        p = self.pattern(
            element, self.U.UIA_RangeValuePatternId, self.U.IUIAutomationRangeValuePattern
        )
        return p.CurrentValue, p.CurrentMinimum, p.CurrentMaximum

    def set_range(self, element, value):
        p = self.pattern(
            element, self.U.UIA_RangeValuePatternId, self.U.IUIAutomationRangeValuePattern
        )
        p.SetValue(float(value))

    def toggle(self, element) -> bool:
        p = self.pattern(element, self.U.UIA_TogglePatternId, self.U.IUIAutomationTogglePattern)
        return bool(p.CurrentToggleState)

    def texts(self, root=None):
        return [
            e.CurrentName for e in self.find_all(root or self.root, self.U.UIA_TextControlTypeId)
        ]

    def edits(self) -> int | None:
        for text in self.texts():
            if text == "No edits":
                return 0
            if text.endswith((" edit", " edits")) and text.split()[0].isdigit():
                return int(text.split()[0])
        return None

    def clock(self) -> float | None:
        for t in self.texts():
            if len(t) == 9 and t[2] == ":" and t[5] == ".":
                return int(t[:2]) * 60 + float(t[3:])
        return None

    # --- acting ---

    def press(self, name, root=None, hwnd=None) -> None:
        root = root or self.root
        element = wait_for(lambda: self.find(root, name), 5, f"the {name} control")
        hwnd = hwnd or self.hwnd
        r = element.CurrentBoundingRectangle
        ox, oy = _client_origin(hwnd)
        x, y = (r.left + r.right) // 2 - ox, (r.top + r.bottom) // 2 - oy
        key, at = self.last_click
        if key == (hwnd, x, y):  # two quick clicks on one spot would be a double click
            time.sleep(max(0.0, 0.7 - (time.monotonic() - at)))
        self.last_click = ((hwnd, x, y), time.monotonic())
        _post_click(hwnd, x, y)
        time.sleep(0.1)

    def press_until(self, name, done, timeout=3.0, root=None, hwnd=None, what=None):
        self.press(name, root, hwnd)
        try:
            return wait_for(done, timeout, what or name)
        except AppError:
            self.press(name, root, hwnd)  # a click can be lost while the app is busy
            return wait_for(done, timeout * 2, what or name)

    # --- opening ---

    def open(self) -> None:
        def main():
            for hwnd in _windows_of(self.s.pid):
                if _class_name(hwnd).startswith("JUCE_") and not _title(hwnd):
                    root = self.uia.ElementFromHandle(hwnd)
                    if self.find(root, "Rescan"):
                        return hwnd, root
            return None

        self.hwnd, self.root = wait_for(main, 45, "the main window", 0.3)
        from . import native_audio

        # the app opens its audio output a moment after its window
        wait_for(lambda: native_audio.mute(self.s.pid) or True, 15, "its audio to open", 0.3)

    # --- one pass ---

    def run_pass(
        self, source: Path, steps: list[Any], work: Path
    ) -> tuple[Path, list[dict | None]]:
        self.undo_all()
        self.load(source)
        if not any(step.type == "distance" for step in steps):
            self.set_distance(False)  # a Distance left on would color the edit
        settings: list[dict | None] = []
        try:
            for step in steps:
                if step.type == "distance":
                    self.set_distance(True)
                    settings.append(self.distance_settings(step))
                    if not any(s.type != "distance" for s in steps):
                        # Save As needs an edit; two reverses are an exact no-op
                        self.apply("REVERSE")
                        self.apply("REVERSE")
                elif step.type == "variation":
                    settings.append(self.variation(step))
                else:
                    self.apply(native.EDIT_BUTTONS[step.type])
                    settings.append(None)
            out = work / f"{uuid.uuid4().hex}.wav"
            self.save_as(out)
        finally:
            self.undo_all()
            if any(s.type == "distance" for s in steps):
                # leave Distance off and neutral, so it can't color the next sound
                self.distance_settings(native.NativeDistance(type="distance", distance=0, pan=0))
                self.set_distance(False)
            for old in self.s.work.iterdir():
                old.unlink(missing_ok=True)
        return out, settings

    def load(self, source: Path) -> None:
        import soundfile

        for old in self.s.work.iterdir():
            old.unlink(missing_ok=True)
        copy = self.s.work / f"{uuid.uuid4().hex[:10]}.wav"
        shutil.copyfile(source, copy)
        U = self.U

        def prompt():
            return self.find(self.root, "Add", U.UIA_ButtonControlTypeId) or self.find(
                self.root, "OK", U.UIA_ButtonControlTypeId
            )

        self.press_until("Rescan", prompt, 5, what="the new sound to be found")
        for _ in range(3):
            if not prompt():
                break
            self.press("Add" if self.find(self.root, "Add", U.UIA_ButtonControlTypeId) else "OK")
            time.sleep(0.3)
        wait_for(lambda: not prompt() and "1 file" in self.texts(), 10, "the new sound to show")
        info = soundfile.info(str(copy))
        seconds = info.frames / info.samplerate
        for _ in range(4):
            rows = self._rows()
            if len(rows) != 1:
                raise AppError("Telescope's work folder holds more than the one sound.")
            selection = self.pattern(
                rows[0], U.UIA_SelectionItemPatternId, U.IUIAutomationSelectionItemPattern
            )
            from . import native_audio

            native_audio.mute(self.s.pid)  # checked before every selection
            old = self.clock()
            if selection.CurrentIsSelected:
                selection.RemoveFromSelection()
                time.sleep(0.3)
            selection.Select()
            try:
                # Selecting plays the sound, so a clock that moves and stays within the new length,
                # or shows the length, means this sound is the one loaded.
                wait_for(
                    lambda old=old: (
                        (c := self.clock()) is not None
                        and (abs(c - seconds) < 0.002 or (c != old and 0 < c <= seconds + 0.002))
                    ),
                    4,
                    "",
                )
                break
            except AppError:
                continue
        else:
            raise AppError("Telescope didn't load the sound.")
        try:  # the edit count can take a moment to settle after a new sound loads
            wait_for(lambda: self.edits() == 0, 3, "")
        except AppError:
            self.undo_all()
            if self.edits() != 0:
                raise AppError("Telescope loaded the sound with edits pending.") from None

    def _rows(self):
        U = self.U
        tables = self.find_all(self.root, U.UIA_TableControlTypeId)
        return (
            self.find_all(tables[0], U.UIA_ListItemControlTypeId, U.TreeScope_Children)
            if tables
            else []
        )

    def apply(self, button: str) -> None:
        before = self.edits() or 0
        self.press_until(button, lambda: (self.edits() or 0) > before, 3, what=f"{button} to apply")
        # the edit itself can take a while on long sounds
        wait_for(lambda: (self.edits() or 0) > before, 30, f"{button} to apply")

    def undo_all(self) -> None:
        for _ in range(30):
            count = self.edits()
            if count == 0:
                return
            if count is None:
                time.sleep(0.2)
                continue
            self.press_until(
                "UNDO", lambda count=count: (self.edits() or 0) < count, 2, what="undo"
            )
        raise AppError("Couldn't undo the edits in Telescope.")

    # --- Distance ---

    def distance_window(self):
        for hwnd in _windows_of(self.s.pid):
            if hwnd == self.hwnd:
                continue
            with contextlib.suppress(Exception):
                root = self.uia.ElementFromHandle(hwnd)
                if self.find(root, "POSITION"):
                    return hwnd, root
        return None

    def _close_distance_window(self) -> None:
        if found := self.distance_window():
            self.press_until("CLOSE", lambda: not self.distance_window(), 2, found[1], found[0],
                             "the Distance window to close")  # fmt: skip

    def set_distance(self, on: bool) -> None:
        """DISTANCE shows no state. Pressing it opens its window only when it turns on, so its
        state is worked out once per launch and then kept track of."""
        self._close_distance_window()
        if self.s.distance_on is on:
            return
        for _ in range(2):
            self.press("DISTANCE")
            try:
                wait_for(self.distance_window, 2.5, "")
                now_on = True
            except AppError:
                now_on = False
            self._close_distance_window()
            self.s.distance_on = now_on
            if now_on == on:
                return
        self.s.distance_on = None
        raise AppError("Couldn't switch Telescope's Distance on or off.")

    def distance_settings(self, step) -> dict:
        if not self.distance_window():
            self.press_until(
                "DistanceSettings", self.distance_window, 3, what="the Distance window"
            )
        hwnd, root = wait_for(self.distance_window, 5, "the Distance window")
        self._set_pad(hwnd, root, step.distance, step.pan)
        box = self.find(root, "Enable room reverb")
        if self.toggle(box) != step.reverb:
            self.press_until(
                "Enable room reverb", lambda: self.toggle(box) == step.reverb, 1.5, root, hwnd
            )
        slider = self.find_all(root, self.U.UIA_SliderControlTypeId)[0]
        self._click_slider(hwnd, slider, step.room_size)
        got = self._read_distance(root)
        self.press_until("CLOSE", lambda: not self.distance_window(), 2, root, hwnd,
                         "the Distance window to close")  # fmt: skip
        return got

    def _read_distance(self, root) -> dict:
        t = self.texts(root)
        pan = t[t.index("Pan") + 1]
        slider = self.find_all(root, self.U.UIA_SliderControlTypeId)[0]
        return {
            "distance": float(t[t.index("Distance") + 1].rstrip(" %")),
            "pan": 0 if pan == "C" else int(pan[:-1]) * (-1 if pan.endswith("L") else 1),
            "reverb": self.toggle(self.find(root, "Enable room reverb")),
            "room_size": round(self.range_of(slider)[0], 1),
        }

    def _set_pad(self, hwnd, root, distance, pan) -> None:
        """Click the POSITION pad, read the values back, and nudge until they match."""
        pads = [
            e for e in self.find_all(root, self.U.UIA_CustomControlTypeId) if e.CurrentName == ""
        ]

        def area(element) -> int:
            r = element.CurrentBoundingRectangle
            return (r.right - r.left) * (r.bottom - r.top)

        pad = max(pads[1:] or pads, key=area)
        r = pad.CurrentBoundingRectangle
        left, top, _, _ = _window_rect(hwnd)
        fx, fy = 0.5 + pan / 200.0, 1.0 - distance / 100.0
        got = None
        for _ in range(5):
            x = int(r.left + min(max(fx, 0), 1) * (r.right - r.left - 1)) - left
            y = int(r.top + min(max(fy, 0), 1) * (r.bottom - r.top - 1)) - top
            _post_click(hwnd, x, y)
            time.sleep(0.35)
            got = self._read_distance(root)
            dd, dp = got["distance"] - distance, got["pan"] - pan
            if abs(dd) <= 1.0 and abs(dp) <= 2:
                return
            fy += dd / 100.0
            fx -= dp / 200.0
        raise AppError(f"Couldn't set Distance to {distance}% and pan {pan}; it reads {got}.")

    def _click_slider(self, hwnd, slider, value) -> None:
        """A slider set through UI Automation moves but Distance ignores it, so click its track."""
        _, low, high = self.range_of(slider)
        r = slider.CurrentBoundingRectangle
        ox, oy = _client_origin(hwnd)
        share = (value - low) / (high - low)
        got = None
        for _ in range(6):
            if got is not None and abs(got - value) <= 1:
                return
            x = int(r.left + 6 + min(max(share, 0), 1) * (r.right - r.left - 12)) - ox
            _post_click(hwnd, x, (r.top + r.bottom) // 2 - oy)
            time.sleep(0.5)
            got = self.range_of(slider)[0]
            share += (value - got) / (high - low)
        if abs(got - value) > 1:
            raise AppError(f"Couldn't set the room size to {value}; it reads {got}.")

    # --- Variation ---

    CHECKS = {
        "link_pitch_and_volume": "Link pitch & volume modulation",
        "randomize_eq": "Randomize EQ (low / mid / high)",
        "time_stretch": "Time Stretch (random length & pitch)",
        "preserve_formants": "Preserve formants",
    }
    SLIDERS = {"Pitch": "pitch", "Volume": "volume", "Control Points": "control_points",
               "Fade In": "fade_in", "Fade Out": "fade_out", "Humanize": "humanize"}  # fmt: skip

    def _sliders(self) -> dict:
        """Name each unnamed slider by the section header and label in front of it."""
        U = self.U
        out, section, label, on = {}, None, None, False
        for element in self.walk(self.root):
            kind, name = element.CurrentControlType, element.CurrentName
            if name == "MODE":
                on = True
            if not on:
                continue
            if name == "CANCEL":
                break
            if kind == U.UIA_TextControlTypeId and name.isupper():
                section = name.title()
            elif kind == U.UIA_TextControlTypeId and name.endswith(":"):
                label = name[:-1]
            elif kind == U.UIA_SliderControlTypeId:
                key = self.SLIDERS.get(section if label == "Amount" else label)
                if key:
                    out[key] = element
        return out

    def variation(self, step) -> dict:
        panel = lambda: self.find(self.root, "FOLEY")
        self.press_until("VariationsSettings", panel, 3, what="the Variation panel")
        mode = step.mode.upper()
        if not self.toggle(self.find(self.root, mode)):
            self.press_until(mode, lambda: self.toggle(self.find(self.root, mode)), 1.5)
        sliders = self._sliders()
        missing = set(self.SLIDERS.values()) - set(sliders)
        if missing:
            raise AppError(f"Telescope's Variation panel has changed: {sorted(missing)} not found.")
        for key, element in sliders.items():
            want = getattr(step, key)
            if abs(self.range_of(element)[0] - want) > 0.01:  # each change takes about 2 s
                self.set_range(element, want)
        for key, label in self.CHECKS.items():
            box = self.find(self.root, label)
            want = getattr(step, key)
            if self.toggle(box) != want:
                self.press_until(label, lambda b=box, w=want: self.toggle(b) == w, 1.5)
        got: dict[str, Any] = {key: round(self.range_of(e)[0], 1) for key, e in sliders.items()}
        got["control_points"] = int(got["control_points"])
        for key, label in self.CHECKS.items():
            got[key] = self.toggle(self.find(self.root, label))
        got["mode"] = "melodic" if self.toggle(self.find(self.root, "MELODIC")) else "foley"
        before = self.edits() or 0
        self.press_until("APPLY", lambda: not panel(), 3, what="the Variation panel to close")
        wait_for(lambda: (self.edits() or 0) > before, 60, "the variation to finish")
        return got

    # --- saving ---

    def save_as(self, out: Path) -> None:
        U, uia = self.U, self.uia
        before = set(_windows_of(self.s.pid))
        dialog = self.press_until(
            "SAVE AS", lambda: [h for h in _windows_of(self.s.pid)
                                if h not in before and _class_name(h) == "#32770"], 3,
            what="the Save dialog")[0]  # fmt: skip
        root = wait_for(lambda: uia.ElementFromHandle(dialog), 5, "the Save dialog")
        box = wait_for(lambda: root.FindFirst(U.TreeScope_Descendants, uia.CreateAndCondition(
            uia.CreatePropertyCondition(U.UIA_AutomationIdPropertyId, "1001"),
            uia.CreatePropertyCondition(U.UIA_ControlTypePropertyId, U.UIA_EditControlTypeId))),
            5, "the file name box")  # fmt: skip
        value = self.pattern(box, U.UIA_ValuePatternId, U.IUIAutomationValuePattern)
        last, end = None, time.monotonic() + 3
        while time.monotonic() < end:  # let the dialog fill in its default name first
            if (now := value.CurrentValue) == last and now.strip():
                break
            last = now
            time.sleep(0.15)
        if not value.CurrentValue.strip():
            value.SetValue("telescope_edited.wav")
        existing = {f.name for f in self.s.work.iterdir()}
        save = root.FindFirst(
            U.TreeScope_Children, uia.CreatePropertyCondition(U.UIA_AutomationIdPropertyId, "1")
        )
        wait_for(lambda: save.CurrentIsEnabled, 5, "the Save button")
        user32.PostMessageW(save.CurrentNativeWindowHandle, BM_CLICK, 0, 0)

        def written():
            new = [f for f in self.s.work.glob("*.wav") if f.name not in existing]
            if len(new) != 1:
                return None
            size = new[0].stat().st_size
            time.sleep(0.15)
            return new[0] if size > 44 and new[0].stat().st_size == size else None

        made = wait_for(written, 30, "the file to be saved")
        if user32.IsWindow(dialog) and user32.IsWindowVisible(dialog):
            raise AppError("Telescope's Save dialog stayed open.")
        shutil.move(str(made), str(out))


class Driver:
    """What `native.run_steps` uses: one pass at a time through the shared hidden app."""

    def __init__(self):
        with self._turn():
            self.version = Session.get().version

    def run_pass(self, source: Path, steps: list[Any], work: Path):
        with self._turn():
            return Session.get().run_pass(source, steps, work)

    @contextlib.contextmanager
    def _turn(self):
        if not Session.in_use.acquire(timeout=150):
            raise AppError("Telescope is busy with another sound. Try again in a minute.")
        try:
            yield
        finally:
            Session.in_use.release()
