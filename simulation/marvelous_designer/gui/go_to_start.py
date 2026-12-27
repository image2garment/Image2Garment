"""Press "Go to Start" in Marvelous Designer's Animation Editor.

    python -m gui.go_to_start

This moves the avatar to its frame-0 pose, which MoveAnimationFrame(0) does not do for a project opened from a script.
"""
import time

import win32gui

from gui import windows

BUTTON_NAME = "Go to Start"
# Where the playback buttons are, relative to the MD window: maximised, 1920x1080, 100% scaling, default layout.
BUTTON_X_RANGE = (0, 220)
BUTTON_Y_RANGE = (690, 770)


def press():
    window = windows.bring_to_front()
    left, top, _, _ = win32gui.GetWindowRect(window)
    for button in windows.element(window).descendants(control_type="Button"):
        try:
            if (button.window_text() or "").strip() != BUTTON_NAME:
                continue
            box = button.rectangle()
        except Exception:
            continue
        x, y = (box.left + box.right) // 2 - left, (box.top + box.bottom) // 2 - top
        if BUTTON_X_RANGE[0] <= x <= BUTTON_X_RANGE[1] and BUTTON_Y_RANGE[0] <= y <= BUTTON_Y_RANGE[1]:
            windows.require_front()
            button.click_input()
            time.sleep(1.6)
            return
    raise SystemExit(f"no '{BUTTON_NAME}' button at the expected place; is the Animation Editor open?")


def main():
    for attempt in range(4):
        try:
            return press()
        except windows.NotInFront:
            if attempt == 3:
                raise
            time.sleep(2)


if __name__ == "__main__":
    main()
