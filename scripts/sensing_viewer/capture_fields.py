"""Shared input widgets for live capture settings."""

from PyQt6 import QtWidgets


from .parameter_edit import on_blur


class CaptureFields:
    """Bind one set of typed inputs to the owning panel's edit callback."""

    def add(self, form, key, label, options=None):
        if options is None:
            # The viewer theme gives checked buttons the same highlight as DD MTI.
            item = QtWidgets.QPushButton(label, checkable=True)
            item.toggled.connect(lambda value: self.edit(key, value))
        elif isinstance(options[0], str):
            item = QtWidgets.QComboBox()
            item.addItems(options)
            on_blur(item, lambda: self.edit(key, item.currentText()))
        else:
            item = QtWidgets.QDoubleSpinBox() if key.endswith("_hz") else QtWidgets.QSpinBox()
            item.setRange(*options)
            item.setKeyboardTracking(False)
            if key.endswith("bin_count"):
                item.setSingleStep(2)
            on_blur(item, lambda: self.edit(key, item.value()))
        self.inputs[key] = item
        if options is None:
            form.addRow(item)
        else:
            form.addRow(label, item)

    def _show_field(self, key, visible):
        field = self.inputs[key]
        form = field.parentWidget().layout()
        field.setVisible(visible)
        form.labelForField(field).setVisible(visible)
