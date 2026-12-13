"""Enumerate Windows DirectShow camera names matching OpenCV CAP_DSHOW indices."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2


def list_cameras() -> List[Tuple[int, str]]:
    """Return list of (camera_index, friendly_name) in OpenCV CAP_DSHOW order."""
    names = _enum_dshow_video_devices()
    if names:
        # Handle duplicate device names cleanly while preserving index
        counts: Dict[str, int] = {}
        result: List[Tuple[int, str]] = []
        for idx, name in enumerate(names):
            counts[name] = counts.get(name, 0) + 1
            label = f"{name} (#{counts[name]})" if counts[name] > 1 else name
            result.append((idx, label))
        return result

    # Fallback probe if DirectShow enumeration is unavailable
    fallback: List[Tuple[int, str]] = []
    for idx in range(5):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            fallback.append((idx, f"Camera {idx}"))
            cap.release()
    return fallback or [(0, "Camera 0")]


def _enum_dshow_video_devices() -> List[str]:
    """Query DirectShow ICreateDevEnum for CLSID_VideoInputDeviceCategory."""
    try:
        import ctypes
        from ctypes import POINTER, byref, c_ulong, c_void_p
        import comtypes
        from comtypes import COMMETHOD, GUID, HRESULT, IUnknown
        from comtypes.automation import VARIANT

        class IPersist(IUnknown):
            _iid_ = GUID("{0000010C-0000-0000-C000-000000000046}")
            _methods_ = [
                COMMETHOD([], HRESULT, "GetClassID", (["out"], POINTER(GUID), "pClassID")),
            ]

        class IPersistStream(IPersist):
            _iid_ = GUID("{00000109-0000-0000-C000-000000000046}")
            _methods_ = [
                COMMETHOD([], HRESULT, "IsDirty"),
                COMMETHOD([], HRESULT, "Load", (["in"], c_void_p, "pStm")),
                COMMETHOD([], HRESULT, "Save", (["in"], c_void_p, "pStm"), (["in"], ctypes.c_int, "fClearDirty")),
                COMMETHOD([], HRESULT, "GetSizeMax", (["out"], POINTER(ctypes.c_ulonglong), "pcbSize")),
            ]

        class IPropertyBag(IUnknown):
            _iid_ = GUID("{55272A00-42CB-11CE-8135-00AA004BB851}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "Read",
                    (["in"], ctypes.c_wchar_p, "pszPropName"),
                    (["in", "out"], POINTER(VARIANT), "pVar"),
                    (["in"], c_void_p, "pErrorLog"),
                ),
            ]

        class IMoniker(IPersistStream):
            _iid_ = GUID("{0000000F-0000-0000-C000-000000000046}")
            _methods_ = [
                COMMETHOD([], HRESULT, "BindToObject", (["in"], c_void_p, "pbc"), (["in"], c_void_p, "pmkToLeft"), (["in"], POINTER(GUID), "riidResult"), (["out"], POINTER(c_void_p), "ppvResult")),
                COMMETHOD([], HRESULT, "BindToStorage", (["in"], c_void_p, "pbc"), (["in"], c_void_p, "pmkToLeft"), (["in"], POINTER(GUID), "riid"), (["out"], POINTER(POINTER(IPropertyBag)), "ppvObj")),
            ]

        class IEnumMoniker(IUnknown):
            _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "Next",
                    (["in"], c_ulong, "celt"),
                    (["out"], POINTER(POINTER(IMoniker)), "rgelt"),
                    (["out"], POINTER(c_ulong), "pceltFetched"),
                ),
            ]

        class ICreateDevEnum(IUnknown):
            _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "CreateClassEnumerator",
                    (["in"], POINTER(GUID), "clsidDeviceClass"),
                    (["out"], POINTER(POINTER(IEnumMoniker)), "ppEnumMoniker"),
                    (["in"], c_ulong, "dwFlags"),
                ),
            ]

        CLSID_SystemDeviceEnum = GUID("{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}")
        CLSID_VideoInputDeviceCategory = GUID("{860BB310-5D01-11D0-BD3B-00A0C911CE86}")

        comtypes.CoInitialize()
        try:
            dev_enum = comtypes.CoCreateInstance(CLSID_SystemDeviceEnum, interface=ICreateDevEnum)
            enum_moniker = dev_enum.CreateClassEnumerator(byref(CLSID_VideoInputDeviceCategory), 0)
            if not enum_moniker:
                return []

            devices: List[str] = []
            while True:
                moniker, fetched = enum_moniker.Next(1)
                if not fetched or not moniker:
                    break
                try:
                    prop_bag = moniker.BindToStorage(None, None, byref(IPropertyBag._iid_))
                    var = VARIANT()
                    var = prop_bag.Read("FriendlyName", var, None)
                    if var:
                        devices.append(str(var))
                except Exception:
                    devices.append(f"Camera {len(devices)}")
            return devices
        finally:
            comtypes.CoUninitialize()
    except Exception:
        return []
