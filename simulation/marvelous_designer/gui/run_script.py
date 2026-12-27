"""Load a script into Marvelous Designer's Python Editor (Script > Python Editor) and run it.

    python -m gui.run_script <script.py> <log file that the script writes>

Returns once the log file changes, which shows that the script has started.
"""
import os
import sys
import time

import win32gui
from pywinauto import Application, keyboard, mouse

from gui import windows

# Click positions for a 1920x1080 screen at 100% scaling. The first is relative to the MD window, the others to the
# Python Editor window; these icons have no name that UI Automation can find.
SCRIPT_MENU = (807, 24)
OPEN_ICON = (617, 47)
RUN_ICON = (88, 47)
START_TIMEOUT = 160  # seconds


def editor_window():
    for window, window_class, _, box in windows.md_windows():
        if box[2] - box[0] < 1200 and box[3] - box[1] > 400 and window_class.startswith("Qt"):
            return window, box
    return None


def menus():
    return [window for window, window_class, _, _ in windows.md_windows() if "Popup" in window_class]


def wait_for_menu(menus_before, timeout=6.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        new = [menu for menu in menus() if menu not in menus_before]
        if new:
            time.sleep(0.35)  # until its items are there
            return new[-1]
        time.sleep(0.2)
    raise SystemExit("the Script menu did not open")


def open_editor():
    if editor_window():
        return editor_window()
    main_window = windows.bring_to_front()
    time.sleep(0.8)
    for _ in range(4):
        if not menus():
            break
        keyboard.send_keys("{ESC}")
        time.sleep(0.4)

    menus_before = menus()
    windows.require_front()
    try:
        items = windows.element(main_window).descendants(control_type="MenuItem")
        next(item for item in items if (item.window_text() or "").strip() == "Script").click_input()
    except Exception:
        box = windows.element(main_window).rectangle()
        mouse.click(coords=(box.left + SCRIPT_MENU[0], box.top + SCRIPT_MENU[1]))
    for item in windows.element(wait_for_menu(menus_before)).descendants():
        if (item.window_text() or "").strip() == "Python Editor":
            box = item.rectangle()
            windows.require_front()
            mouse.click(coords=((box.left + box.right) // 2, (box.top + box.bottom) // 2))
            break
    time.sleep(2.5)
    if not editor_window():
        raise SystemExit("the Python Editor did not open")
    return editor_window()


def click_in_editor(window, box, icon):
    windows.raise_window(window)
    time.sleep(0.5)
    windows.require_front()
    mouse.click(coords=(box[0] + icon[0], box[1] + icon[1]))


def dialogs():
    return [(window, title, box) for window, window_class, title, box in windows.md_windows()
            if window_class == "#32770"]


def dismiss_errors():
    """Close the small message with only an OK button that appears when MD rejects a path."""
    for window, _, _ in dialogs():
        try:
            dialog = Application(backend="win32").connect(handle=window).window(handle=window)
            buttons = [c.window_text() for c in dialog.children() if c.friendly_class_name() == "Button"]
            if buttons == ["OK"]:
                dialog.child_window(title="OK", class_name="Button").click()
                time.sleep(0.5)
        except Exception:
            pass


def load(script_path):
    """Fill in the file dialog and check it: a path that was not accepted would run the previous script again."""
    click_in_editor(*open_editor(), OPEN_ICON)
    time.sleep(2)
    window = next((w for w, title, box in dialogs() if "Open" in title and box[2] - box[0] > 600), None)
    if window is None:
        raise SystemExit("the file dialog did not open")
    dialog = Application(backend="win32").connect(handle=window).window(handle=window)
    for _ in range(3):
        dialog.set_focus()
        time.sleep(0.4)
        field = dialog.child_window(class_name="Edit", found_index=0)
        field.set_edit_text(script_path)
        time.sleep(0.4)
        if os.path.normcase((field.window_text() or "").strip().strip('"')) == os.path.normcase(script_path):
            try:
                dialog.child_window(title="&Open", class_name="Button").click()
            except Exception:
                dialog.set_focus()
                keyboard.send_keys("{ENTER}")
            for _ in range(12):
                time.sleep(0.4)
                if not win32gui.IsWindow(window) or not win32gui.IsWindowVisible(window):
                    time.sleep(1)
                    return
        dismiss_errors()
    raise SystemExit("the file dialog did not accept the script")


def main():
    script_path = os.path.normpath(os.path.abspath(sys.argv[1]))  # the dialog needs backslashes
    log_path = sys.argv[2]
    modified_before = os.path.getmtime(log_path) if os.path.exists(log_path) else 0
    load(script_path)
    click_in_editor(*editor_window(), RUN_ICON)
    deadline = time.time() + START_TIMEOUT
    while time.time() < deadline:
        if os.path.exists(log_path) and os.path.getmtime(log_path) > modified_before:
            return
        time.sleep(2)
    raise SystemExit("the script did not start")


if __name__ == "__main__":
    main()
