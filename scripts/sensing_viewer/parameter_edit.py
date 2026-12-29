"""Commit edited parameters once on Enter or focus loss."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6 import QtCore, QtWidgets


class _ParameterEdit(QtCore.QObject):
    committed = QtCore.pyqtSignal()

    def __init__(self, field, commit):
        super().__init__(field)
        self.commit = commit
        self.initial = None
        self.changed = False
        if isinstance(field, QtWidgets.QLineEdit):
            self.read = field.text
            field.textEdited.connect(self.mark)
        elif isinstance(field, QtWidgets.QComboBox):
            field.view().installEventFilter(self)
            self.read = field.currentIndex
            field.currentIndexChanged.connect(self.mark)
        else:
            self.read = field.value
            field.setKeyboardTracking(False)
            field.valueChanged.connect(self.mark)
        field.installEventFilter(self)

    def mark(self, *_):
        if self.initial is not None:
            self.changed = True

    def eventFilter(self, field, event):
        kind = event.type()
        if kind == QtCore.QEvent.Type.KeyPress and event.key() in (
            QtCore.Qt.Key.Key_Return,
            QtCore.Qt.Key.Key_Enter,
        ):
            if field is not self.parent():
                # Let the popup select the highlighted item before committing it.
                QtCore.QTimer.singleShot(0, self.parent().clearFocus)
                return False
            field.clearFocus()
            return True
        if field is not self.parent() or kind not in (
            QtCore.QEvent.Type.FocusIn,
            QtCore.QEvent.Type.FocusOut,
        ):
            return False
        if kind == QtCore.QEvent.Type.FocusOut and (
            event.reason() == QtCore.Qt.FocusReason.PopupFocusReason
            or (isinstance(field, QtWidgets.QComboBox) and field.view().isVisible())
        ):
            return False
        if kind == QtCore.QEvent.Type.FocusIn:
            if self.initial is not None:
                return False
            self.initial = self.read()
            self.changed = False
        elif self.initial is not None:
            if isinstance(field, QtWidgets.QAbstractSpinBox):
                field.interpretText()
            original, self.initial = self.initial, None
            if self.changed and self.read() != original and field.isEnabled() and field.isVisible():
                self.commit()
                self.committed.emit()
        return False


def on_blur(field: QtWidgets.QWidget, commit: Callable[[], None]) -> None:
    """Bind a line edit, spin box or combo box without submitting programmatic refreshes."""
    field._parameter_edit = _ParameterEdit(field, commit)


def is_editing(field: QtWidgets.QWidget) -> bool:
    """Keep the editor protected while its popup temporarily holds focus."""
    binding = getattr(field, "_parameter_edit", None)
    return field.hasFocus() or (binding is not None and binding.initial is not None)
