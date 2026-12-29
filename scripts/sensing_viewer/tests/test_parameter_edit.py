import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtWidgets
from PyQt6.QtTest import QTest

from sensing_viewer.parameter_edit import on_blur


class ParameterEditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.panel = QtWidgets.QWidget()
        self.panel.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.addCleanup(self.panel.close)
        layout = QtWidgets.QVBoxLayout(self.panel)
        self.label = QtWidgets.QLabel("Parameter")
        self.line = QtWidgets.QLineEdit()
        self.combo = QtWidgets.QComboBox()
        self.combo.addItems(["one", "two", "three"])
        self.spin = QtWidgets.QSpinBox()
        self.sent = []
        for field in (self.label, self.line, self.combo, self.spin):
            layout.addWidget(field)
        on_blur(self.line, lambda: self.sent.append(self.line.text()))
        on_blur(self.combo, lambda: self.sent.append(self.combo.currentText()))
        on_blur(self.spin, lambda: self.sent.append(self.spin.value()))
        self.panel.show()
        self.panel.activateWindow()
        self.app.processEvents()

    def test_click_and_tab(self):
        self.line.setFocus()
        QTest.keyClicks(self.line, "12")
        self.assertEqual(self.sent, [])
        QTest.keyClick(self.line, QtCore.Qt.Key.Key_Tab)
        self.assertEqual(self.sent, ["12"])
        self.spin.setFocus()
        self.spin.selectAll()
        QTest.keyClicks(self.spin, "23")
        QTest.qWait(300)
        self.assertEqual(self.sent, ["12"])
        QTest.mouseClick(self.label, QtCore.Qt.MouseButton.LeftButton)
        self.assertEqual(self.sent, ["12", 23])

    def test_enter_then_focus_loss(self):
        for key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
            self.sent.clear()
            self.line.setFocus()
            QTest.keyClicks(self.line, "12")
            QTest.keyClick(self.line, key)
            self.assertEqual(self.sent, [self.line.text()])
            self.spin.setFocus()
            self.spin.selectAll()
            QTest.keyClicks(self.spin, str(self.spin.value() + 1))
            QTest.keyClick(self.spin, key)
            self.assertEqual(self.sent, [self.line.text(), self.spin.value()])
            self.combo.setFocus()
            QTest.keyClick(self.combo, QtCore.Qt.Key.Key_Down)
            QTest.keyClick(self.combo, key)
            self.assertEqual(self.sent, [self.line.text(), self.spin.value(), self.combo.currentText()])
            self.panel.setFocus()
            self.assertEqual(len(self.sent), 3)

    def test_popup_enter(self):
        self.combo.setFocus()
        self.combo.showPopup()
        self.app.processEvents()
        view = self.combo.view()
        QTest.keyClick(view, QtCore.Qt.Key.Key_Down)
        QTest.keyClick(view, QtCore.Qt.Key.Key_Return)
        self.app.processEvents()
        self.assertEqual(self.sent, ["two"])

    def test_popup(self):
        self.combo.setFocus()
        self.combo.showPopup()
        self.app.processEvents()
        view = self.combo.view()
        pos = view.visualRect(view.model().index(1, 0)).center()
        QTest.mouseClick(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=pos)
        self.app.processEvents()
        self.assertEqual(self.combo.currentText(), "two")
        self.assertEqual(self.sent, [])
        self.line.setFocus()
        self.assertEqual(self.sent, ["two"])

    def test_refresh_and_reverted_edit(self):
        self.panel.setFocus()
        self.spin.setValue(20)
        self.spin.setFocus()
        self.spin.stepUp()
        self.spin.stepDown()
        self.line.setFocus()
        self.line.setText("refresh")
        self.panel.setFocus()
        self.assertEqual(self.sent, [])
