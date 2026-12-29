import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtTest import QTest

from sensing_viewer.parameter_edit import on_blur
from sensing_viewer.parameter_wheel import ParameterWheel


class ParameterWheelTest(unittest.TestCase):
    def test_focus_routing(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.app = app
        scroll = QtWidgets.QScrollArea()
        self.addCleanup(scroll.close)
        panel = QtWidgets.QWidget()
        panel.resize(200, 1000)
        scroll.setWidget(panel)
        scroll.resize(250, 250)
        other = QtWidgets.QLineEdit(panel)
        fields = [QtWidgets.QSpinBox(panel), QtWidgets.QDoubleSpinBox(panel), QtWidgets.QComboBox(panel)]
        fields[-1].addItems(["one", "two", "three"])
        for i, field in enumerate(fields):
            field.move(10, 60 + i * 40)
        self.guard = ParameterWheel(scroll)
        scroll.show()
        app.processEvents()
        bar = scroll.verticalScrollBar()

        def wheel(field):
            event = QtGui.QWheelEvent(
                QtCore.QPointF(10, 10),
                QtCore.QPointF(20, 20),
                QtCore.QPoint(),
                QtCore.QPoint(0, -120),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
                QtCore.Qt.ScrollPhase.ScrollUpdate,
                False,
            )
            app.sendEvent(field, event)
            self.assertTrue(event.isAccepted())

        for field in fields:
            combo = isinstance(field, QtWidgets.QComboBox)
            value = field.currentIndex if combo else field.value
            if not combo:
                field.setValue(1)
            other.setFocus()
            bar.setValue(0)
            sent = []
            on_blur(field, lambda: sent.append(value()))
            old = value()
            target = field if combo else field.lineEdit()
            wheel(target)
            self.assertGreater(bar.value(), 0)
            self.assertEqual(value(), old)
            self.assertFalse(field.hasFocus())
            if combo:
                field.setFocus(QtCore.Qt.FocusReason.TabFocusReason)
            else:
                QTest.mouseClick(target, QtCore.Qt.MouseButton.LeftButton)
            self.assertTrue(field.hasFocus())
            pos = bar.value()
            wheel(target)
            self.assertNotEqual(value(), old)
            for _ in range(4):
                wheel(field)
            self.assertEqual(bar.value(), pos)
            self.assertTrue(field.hasFocus())
            self.assertEqual(sent, [])
            other.setFocus()
            self.assertEqual(sent, [value()])
