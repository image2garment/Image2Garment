"""Find the Marvelous Designer (MD) windows and bring them to the front.

Clicks move the real mouse and land in whatever window is on top. So every click is preceded by a check that MD is in
front, and fails instead of clicking into another program.
"""
import time

import psutil
import win32api
import win32con
import win32gui
import win32process
from pywinauto import Application, Desktop


class NotInFront(RuntimeError):
    pass


def process_name(window):
    try:
        return psutil.Process(win32process.GetWindowThreadProcessId(window)[1]).name()
    except Exception:
        return ""


def md_windows():
    """(handle, class, title, (left, top, right, bottom)) of every visible MD window. Much faster than UI Automation."""
    found = []

    def visit(window, _):
        if win32gui.IsWindowVisible(window) and "Marvelous" in process_name(window):
            found.append((window, win32gui.GetClassName(window), win32gui.GetWindowText(window),
                          win32gui.GetWindowRect(window)))

    win32gui.EnumWindows(visit, None)
    return found


def main_window():
    """By class first, because a minimised window has no useful size."""
    windows = md_windows()
    for window, window_class, _, _ in windows:
        if window_class.endswith("QWindowIcon"):
            return window
    for window, _, _, (left, top, right, bottom) in windows:
        if right - left > 1200 and bottom - top > 800:
            return window
    raise RuntimeError("Marvelous Designer is not open")


def element(window):
    return Desktop(backend="uia").window(handle=window)


def in_front():
    return "Marvelous" in process_name(win32gui.GetForegroundWindow())


def require_front():
    if not in_front():
        name = process_name(win32gui.GetForegroundWindow())
        raise NotInFront(f"{name or 'another program'} is in front of Marvelous Designer; not clicking")


def raise_window(window):
    """Windows lets only the program in front change what is in front, so attach to its input thread first."""
    front = win32gui.GetForegroundWindow()
    if front == window:
        return
    front_thread = win32process.GetWindowThreadProcessId(front)[0]
    own_thread = win32api.GetCurrentThreadId()
    attached = False
    try:
        if front_thread != own_thread:
            win32process.AttachThreadInput(own_thread, front_thread, True)
            attached = True
        if win32gui.IsIconic(window):
            win32gui.ShowWindow(window, win32con.SW_RESTORE)
        win32gui.BringWindowToTop(window)
        win32gui.SetForegroundWindow(window)
    except Exception:
        pass  # the callers check what is in front
    finally:
        if attached:
            try:
                win32process.AttachThreadInput(own_thread, front_thread, False)
            except Exception:
                pass
    time.sleep(0.4)


def bring_to_front(timeout=10.0):
    window = main_window()
    deadline = time.time() + timeout
    while time.time() < deadline:
        raise_window(window)
        if in_front():
            return window
        try:
            element(window).set_focus()
        except Exception:
            pass
        time.sleep(0.5)
    require_front()
    return window


def dismiss_information():
    """Press OK in an 'Information' message, for example about empty UV coordinates in an OBJ file."""
    try:
        app = Application(backend="uia").connect(title_re=".*Marvelous Designer.*", timeout=3)
        for dialog in app.window(title_re=".*Marvelous Designer.*").descendants(control_type="Window"):
            if dialog.window_text().strip() == "Information" and dialog.is_visible():
                for button in dialog.descendants(control_type="Button"):
                    if button.window_text().strip() == "OK" and button.is_visible():
                        button.click_input()
                        return
    except Exception:
        pass  # tried again later
