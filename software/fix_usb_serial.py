"""
fix_usb_serial.py — Apply three Windows fixes for USB CDC serial instability.

Windows-only maintenance helper for the Fabric Analyser's USB-serial link
(e.g. the Pico's CDC port). It applies power-management and driver-buffer
tweaks that reduce dropouts during long scans. Changes are made via
``powercfg`` and the ``HKLM`` registry, so it must run elevated.

Launch (from an Administrator terminal):
    python fix_usb_serial.py

Dependencies: standard library only (``ctypes``, ``subprocess``, ``winreg``);
``winreg`` and the ``powercfg`` tool make this Windows-specific.

Must be run as Administrator.

Fix 1: Disable USB selective suspend in the active power plan (AC + DC).
Fix 2: Disable "allow computer to turn off this device" for all USB devices.
Fix 3: Set maximum receive/transmit buffer sizes for all COM port driver entries.
"""
import ctypes
import subprocess
import sys
import winreg

# Device-setup class GUID for "Ports (COM & LPT)" — its per-instance driver
# subkeys under HKLM Control\Class hold the RxFIFO/TxFIFO buffer settings.
SERIAL_CLASS_GUID = "{4d36e978-e325-11ce-bfc1-08002be10318}"


def _is_admin() -> bool:
    """Return True if the current process has Administrator privileges."""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def fix1_disable_usb_selective_suspend() -> None:
    """Disable USB selective suspend in the active power plan for both AC and
    DC, then re-activate the plan so the change takes effect. Uses ``powercfg``
    with the well-known USB subgroup/setting GUIDs."""
    USB_SUBGROUP = "2a737441-1930-4402-8d77-b2bebba308a3"
    USB_SETTING  = "48e6b7a6-50f5-4782-a5d4-53bb8f07e226"
    for mode in ("ac", "dc"):
        subprocess.run(
            ["powercfg", f"/set{mode}valueindex", "SCHEME_CURRENT",
             USB_SUBGROUP, USB_SETTING, "0"],
            check=True, capture_output=True,
        )
    subprocess.run(["powercfg", "/setactive", "SCHEME_CURRENT"],
                   check=True, capture_output=True)
    print("Fix 1 done: USB selective suspend disabled (AC + DC).")


def fix2_disable_usb_power_management() -> None:
    """Walk every USB device instance under HKLM Enum\\USB and clear its
    ``EnhancedPowerManagementEnabled`` flag (the "allow the computer to turn
    off this device" option). Instances that deny write access are counted as
    skipped rather than aborting the whole pass."""
    base = r"SYSTEM\CurrentControlSet\Enum\USB"
    count = 0
    errors = 0
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as usb_key:
            # Outer loop: enumerate VID/PID subkeys (EnumKey raises OSError past
            # the last index, which is the loop's normal exit).
            i = 0
            while True:
                try:
                    vid_pid = winreg.EnumKey(usb_key, i)
                    i += 1
                except OSError:
                    break
                try:
                    with winreg.OpenKey(usb_key, vid_pid) as vp_key:
                        # Inner loop: enumerate device instances under this VID/PID.
                        j = 0
                        while True:
                            try:
                                instance = winreg.EnumKey(vp_key, j)
                                j += 1
                            except OSError:
                                break
                            params_path = f"{base}\\{vid_pid}\\{instance}\\Device Parameters"
                            try:
                                with winreg.OpenKey(
                                    winreg.HKEY_LOCAL_MACHINE, params_path,
                                    0, winreg.KEY_SET_VALUE,
                                ) as p_key:
                                    winreg.SetValueEx(
                                        p_key, "EnhancedPowerManagementEnabled",
                                        0, winreg.REG_DWORD, 0,
                                    )
                                    count += 1
                            except PermissionError:
                                errors += 1
                            except OSError:
                                pass
                except OSError:
                    pass
    except OSError as e:
        print(f"  Warning: could not open USB registry key: {e}")

    msg = f"Fix 2 done: power management disabled for {count} USB device entries."
    if errors:
        msg += f" ({errors} skipped — permission denied)"
    print(msg)


def fix3_set_com_port_buffers() -> None:
    """For each driver instance under the serial device class, if it has a
    ``PortName`` starting with "COM", write the maximum RxFIFO/TxFIFO buffer
    settings. Skips the non-instance ``Properties`` subkey and any entry that
    lacks a PortName or denies access."""
    base = f"SYSTEM\\CurrentControlSet\\Control\\Class\\{SERIAL_CLASS_GUID}"
    count = 0
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as class_key:
            i = 0
            while True:
                try:
                    subkey_name = winreg.EnumKey(class_key, i)
                    i += 1
                except OSError:
                    break
                if subkey_name == "Properties":
                    continue
                subkey_path = f"{base}\\{subkey_name}"
                try:
                    with winreg.OpenKey(
                        winreg.HKEY_LOCAL_MACHINE, subkey_path,
                        0, winreg.KEY_READ | winreg.KEY_SET_VALUE,
                    ) as sk:
                        try:
                            port_name, _ = winreg.QueryValueEx(sk, "PortName")
                        except OSError:
                            continue
                        if not str(port_name).upper().startswith("COM"):
                            continue
                        # 16 = maximum slider position (~4096 bytes)
                        winreg.SetValueEx(sk, "RxFIFO", 0, winreg.REG_DWORD, 16)
                        winreg.SetValueEx(sk, "TxFIFO", 0, winreg.REG_DWORD, 16)
                        count += 1
                        print(f"  Buffers set to max for {port_name}")
                except (PermissionError, OSError):
                    pass
    except OSError as e:
        print(f"  Warning: could not open serial class registry key: {e}")

    print(f"Fix 3 done: max buffers written for {count} COM port(s).")


def main() -> None:
    """Entry point: require admin, then run all three fixes in order."""
    if not _is_admin():
        print("ERROR: This script must be run as Administrator.")
        print("Right-click your terminal and choose 'Run as administrator', then re-run.")
        sys.exit(1)

    print("Applying USB serial stability fixes...\n")
    fix1_disable_usb_selective_suspend()
    fix2_disable_usb_power_management()
    fix3_set_com_port_buffers()
    print("\nAll fixes applied. Unplug and replug the Pico, then restart the scan.")


if __name__ == "__main__":
    main()
