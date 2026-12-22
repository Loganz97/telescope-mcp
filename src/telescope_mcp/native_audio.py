"""Mutes the hidden Telescope's own audio session (Windows Core Audio). Imported only on Windows.

Selecting a sound in Telescope plays it, so the hidden copy must stay silent. This touches only the
sessions owned by that one process, never the system volume or another program. Windows remembers
a mute for Telescope.exe across launches, so it's undone whenever the hidden copy isn't working.
"""

# ruff: noqa: RUF012  (COM interface tables are class lists by design)
from __future__ import annotations

import ctypes
from ctypes import HRESULT, POINTER, c_float, c_uint, c_void_p, c_wchar_p
from ctypes.wintypes import BOOL, DWORD, LPCWSTR

import comtypes
from comtypes import COMMETHOD, GUID, IUnknown

from . import TelescopeError

LPCGUID = POINTER(GUID)


class IAudioSessionControl(IUnknown):
    _iid_ = GUID("{F4B1A599-7266-4319-A8CA-E70ACB11E8CD}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetState", (["out"], POINTER(c_uint))),
        COMMETHOD([], HRESULT, "GetDisplayName", (["out"], POINTER(c_wchar_p))),
        COMMETHOD([], HRESULT, "SetDisplayName", (["in"], LPCWSTR), (["in"], LPCGUID)),
        COMMETHOD([], HRESULT, "GetIconPath", (["out"], POINTER(c_wchar_p))),
        COMMETHOD([], HRESULT, "SetIconPath", (["in"], LPCWSTR), (["in"], LPCGUID)),
        COMMETHOD([], HRESULT, "GetGroupingParam", (["out"], POINTER(GUID))),
        COMMETHOD([], HRESULT, "SetGroupingParam", (["in"], LPCGUID), (["in"], LPCGUID)),
        COMMETHOD([], HRESULT, "RegisterAudioSessionNotification", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "UnregisterAudioSessionNotification", (["in"], c_void_p)),
    ]


class IAudioSessionControl2(IAudioSessionControl):
    _iid_ = GUID("{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetSessionIdentifier", (["out"], POINTER(c_wchar_p))),
        COMMETHOD([], HRESULT, "GetSessionInstanceIdentifier", (["out"], POINTER(c_wchar_p))),
        COMMETHOD([], HRESULT, "GetProcessId", (["out"], POINTER(DWORD))),
        COMMETHOD([], HRESULT, "IsSystemSoundsSession"),
        COMMETHOD([], HRESULT, "SetDuckingPreference", (["in"], BOOL)),
    ]


class ISimpleAudioVolume(IUnknown):
    _iid_ = GUID("{87CE5498-68D6-44E5-9215-6DA47EF883D8}")
    _methods_ = [
        COMMETHOD([], HRESULT, "SetMasterVolume", (["in"], c_float), (["in"], LPCGUID)),
        COMMETHOD([], HRESULT, "GetMasterVolume", (["out"], POINTER(c_float))),
        COMMETHOD([], HRESULT, "SetMute", (["in"], BOOL), (["in"], LPCGUID)),
        COMMETHOD([], HRESULT, "GetMute", (["out"], POINTER(BOOL))),
    ]


class IAudioSessionEnumerator(IUnknown):
    _iid_ = GUID("{E2F5BB11-0570-40CA-ACDD-3AA01277DEE8}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetCount", (["out"], POINTER(ctypes.c_int))),
        COMMETHOD(
            [],
            HRESULT,
            "GetSession",
            (["in"], ctypes.c_int),
            (["out"], POINTER(POINTER(IAudioSessionControl))),
        ),
    ]


class IAudioSessionManager2(IUnknown):
    _iid_ = GUID("{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}")
    _methods_ = [
        COMMETHOD(
            [],
            HRESULT,
            "GetAudioSessionControl",
            (["in"], LPCGUID),
            (["in"], DWORD),
            (["out"], POINTER(c_void_p)),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "GetSimpleAudioVolume",
            (["in"], LPCGUID),
            (["in"], DWORD),
            (["out"], POINTER(c_void_p)),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "GetSessionEnumerator",
            (["out"], POINTER(POINTER(IAudioSessionEnumerator))),
        ),
        COMMETHOD([], HRESULT, "RegisterSessionNotification", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "UnregisterSessionNotification", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "RegisterDuckNotification", (["in"], LPCWSTR), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "UnregisterDuckNotification", (["in"], c_void_p)),
    ]


class IMMDevice(IUnknown):
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    _methods_ = [
        COMMETHOD(
            [],
            HRESULT,
            "Activate",
            (["in"], POINTER(GUID)),
            (["in"], DWORD),
            (["in"], c_void_p),
            (["out"], POINTER(POINTER(IUnknown))),
        ),
        COMMETHOD([], HRESULT, "OpenPropertyStore", (["in"], DWORD), (["out"], POINTER(c_void_p))),
        COMMETHOD([], HRESULT, "GetId", (["out"], POINTER(c_wchar_p))),
        COMMETHOD([], HRESULT, "GetState", (["out"], POINTER(DWORD))),
    ]


class IMMDeviceCollection(IUnknown):
    _iid_ = GUID("{0BD7A1BE-7A1A-44DB-8397-CC5392387B5E}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetCount", (["out"], POINTER(c_uint))),
        COMMETHOD([], HRESULT, "Item", (["in"], c_uint), (["out"], POINTER(POINTER(IMMDevice)))),
    ]


class IMMDeviceEnumerator(IUnknown):
    _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    _methods_ = [
        COMMETHOD(
            [],
            HRESULT,
            "EnumAudioEndpoints",
            (["in"], DWORD),
            (["in"], DWORD),
            (["out"], POINTER(POINTER(IMMDeviceCollection))),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "GetDefaultAudioEndpoint",
            (["in"], DWORD),
            (["in"], DWORD),
            (["out"], POINTER(POINTER(IMMDevice))),
        ),
    ]


CLSID_MMDeviceEnumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")


def sessions(pid: int):
    """(is_default_output, ISimpleAudioVolume) for each of this process's sessions, on any output."""
    comtypes.CoInitialize()
    devices = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator,
                                        comtypes.CLSCTX_ALL)  # fmt: skip
    default = devices.GetDefaultAudioEndpoint(0, 1).GetId()  # eRender, eMultimedia
    outputs = devices.EnumAudioEndpoints(0, 1)  # eRender, DEVICE_STATE_ACTIVE
    found = []
    for i in range(outputs.GetCount()):
        device = outputs.Item(i)
        manager = device.Activate(IAudioSessionManager2._iid_, comtypes.CLSCTX_ALL, None)
        listing = manager.QueryInterface(IAudioSessionManager2).GetSessionEnumerator()
        for k in range(listing.GetCount()):
            control = listing.GetSession(k).QueryInterface(IAudioSessionControl2)
            try:
                owner = control.GetProcessId()
            except comtypes.COMError:
                continue
            if owner == pid:
                found.append(
                    (device.GetId() == default, control.QueryInterface(ISimpleAudioVolume))
                )
    return found


def mute(pid: int) -> None:
    """Mute and read it back. Fails unless the app has a session on the default output and every
    one of its sessions is muted, so it can never play a sound out loud."""
    found = sessions(pid)
    for _, volume in found:
        volume.SetMute(True, None)
    if not any(default for default, _ in found) or not all(v.GetMute() for _, v in found):
        raise TelescopeError(
            "Couldn't make sure the hidden Telescope is silent, so it was stopped."
        )


def unmute(pid: int) -> None:
    for _, volume in sessions(pid):
        volume.SetMute(False, None)
