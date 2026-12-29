"""Route panel wheel events according to explicit keyboard or mouse focus."""

from __future__ import annotations

from PyQt6 import QtCore, QtWidgets


class ParameterWheel(QtCore.QObject):
    def __init__(self, scroll: QtWidgets.QScrollArea):
        super().__init__(scroll)
        self.scroll = scroll
        for field in scroll.widget().findChildren((QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox)):
            # WheelFocus would select the hovered editor before the wheel handler runs.
            field.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
            field.installEventFilter(self)
            # The text area inside a spin box can receive the wheel directly.
            if (editor := field.lineEdit()) is not None:
                editor.installEventFilter(self)

    def eventFilter(self, field, event):
        if event.type() != QtCore.QEvent.Type.Wheel:
            return False
        if isinstance(field, QtWidgets.QLineEdit):
            field = field.parentWidget()
        if field.hasFocus():
            field.wheelEvent(event)
        else:
            QtCore.QCoreApplication.sendEvent(self.scroll.verticalScrollBar(), event)
        # Even at a numeric limit, never propagate a second scroll to the panel.
        event.accept()
        return True
