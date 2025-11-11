from PyQt5.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSizePolicy, QPushButton
from PyQt5.QtCore import Qt, QTimer, QObject, pyqtSignal
import time
import math
try:
    # import relatif lorsqu'on utilise le package
    from .corde_widget import CordeWidget
except Exception:
    # fallback pour exécution directe du fichier (sans package)
    from corde_widget import CordeWidget
try:
    # integração com o back-end (controlador de simulação)
    from src.back_end.sim_ctrl import SimulationController  # type: ignore
    # SimSettings is optional metadata; if not provided by the backend define a minimal stub
    class SimSettings:
        def __init__(self):
            pass
except Exception:
    # fallback quando executado diretamente sem backend completo
    class SimSettings:  # minimal stub
        def __init__(self):
            pass

    class SimulationController:  # minimal stub que não faz nada
        def __init__(self, *_args, **_kw):
            self.on_started = None
            self.on_finished = None
            self._running = False
        def trigger(self, **_kw):  # simula rápido
            if self._running:
                return
            self._running = True
            if callable(self.on_started):
                try: self.on_started()
                except Exception: pass
            # encerra rapidamente
            if callable(self.on_finished):
                try: self.on_finished("(stub) sem saída")
                except Exception: pass
            self._running = False

try:
    from .settings_dialog import SettingsDialog
except Exception:
    # fallback pour exécution directe du fichier (sans package)
    from settings_dialog import SettingsDialog

# cette classe gère la fenêtre principale de l'application
class MainWindow(QMainWindow):

    # ça marche pour initialiser la fenêtre principale
    def __init__(self, audio_manager=None, sim_ctrl=None):
        super().__init__()
        self.setWindowTitle("Digital Twin – Guitare numérique")
        self.setGeometry(300, 100, 1200, 900)

        # ça dit où appliquer QSS (#MainWindow)
        self.setObjectName("MainWindow")
        self.audio_manager = audio_manager

        # ça dit quel est le titre (utilise QSS #TitleLabel)
        self.title_label = QLabel("Guitare numérique")
        self.title_label.setObjectName("TitleLabel")
        self.title_label.setAlignment(Qt.AlignCenter)

        # bouton de paramètres (coin supérieur droit)
        self.settings_button = QPushButton("⚙")
        self.settings_button.setObjectName("SettingsButton")
        self.settings_button.setCursor(Qt.PointingHandCursor)
        # ouvre le dialogue des paramètres (style carte)
        self.settings_button.clicked.connect(self._open_settings_dialog)

        # ça crée le widget de la corde à l'intérieur d'un conteneur centré
        self.corde_widget = CordeWidget()
        self.corde_widget.setMinimumHeight(200)  # hauteur minimum du widget
        self.corde_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)  # permet d'étendre horizontalement mais pas verticalement
        # clique/touche sur la corde -> déclenche simulation avec positions en pourcentage
        def _on_click(pos_norm: float):
            try:
                note_pct = float(self.corde_widget.cursor_pos) * 100.0
                pluck_pct = float(self.corde_widget.strike_cursor_pos) * 100.0
                # nós mais próximos de cada cursor
                try:
                    node_note = self.corde_widget.nearest_node_index(self.corde_widget.cursor_pos)
                except Exception:
                    node_note = None
                try:
                    node_strike = self.corde_widget.nearest_node_index(self.corde_widget.strike_cursor_pos)
                except Exception:
                    node_strike = None
                # elementos mais próximos e posição física (m)
                try:
                    elem_note = self.corde_widget.nearest_element_index(self.corde_widget.cursor_pos)
                    x_note = self.corde_widget.frac_to_meters(self.corde_widget.cursor_pos)
                except Exception:
                    elem_note, x_note = None, None
                try:
                    elem_strike = self.corde_widget.nearest_element_index(self.corde_widget.strike_cursor_pos)
                    x_strike = self.corde_widget.frac_to_meters(self.corde_widget.strike_cursor_pos)
                except Exception:
                    elem_strike, x_strike = None, None
                # Marque excitation et démarre simulation
                self._last_pluck = "✔"
                self._update_cursor_status()
                self._pluck_timer.start(500)
                # include wall-clock timestamp and node hints when available
                trigger_payload = {
                    "note_cursor_pos_percent": note_pct,
                    "pluck_cursor_pos_percent": pluck_pct,
                    "excited": True,
                    "wall_ts": time.perf_counter(),
                }
                try:
                    if node_note is not None:
                        trigger_payload["note_node"] = int(node_note)
                except Exception:
                    pass
                try:
                    if node_strike is not None:
                        trigger_payload["pluck_node"] = int(node_strike)
                except Exception:
                    pass
                self.sim_ctrl.trigger(**trigger_payload)
                # --- feedback terminal ---
                try:
                    note_info = f"Nœud {node_note}, Élément {elem_note}, x={x_note:.3f} m" if (node_note is not None and elem_note is not None and x_note is not None) else None
                except Exception:
                    note_info = None
                try:
                    strike_info = f"Nœud {node_strike}, Élément {elem_strike}, x={x_strike:.3f} m" if (node_strike is not None and elem_strike is not None and x_strike is not None) else None
                except Exception:
                    strike_info = None
                if note_info and strike_info:
                    print(f"Clique détecté: Note = {note_pct:.1f}% ({note_info}), Pincer = {pluck_pct:.1f}% ({strike_info})")
                elif note_info:
                    print(f"Clique détecté: Note = {note_pct:.1f}% ({note_info}), Pincer = {pluck_pct:.1f}%")
                elif strike_info:
                    print(f"Clique détecté: Note = {note_pct:.1f}%, Pincer = {pluck_pct:.1f}% ({strike_info})")
                else:
                    print(f"Clique détecté: Note = {note_pct:.1f}%, Pincer = {pluck_pct:.1f}%")
            except Exception:
                pass
        try:
            self.corde_widget.clickedAt.connect(_on_click)  # type: ignore[attr-defined]
        except Exception:
            pass

        # ça crée le conteneur centré qui contient la corde
        self.string_container = QWidget()
        self.string_container.setObjectName("StringContainer")
        self.string_container.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.string_container.setMaximumWidth(1400)

        # création du layout interne pour le conteneur de la corde
        inner_v = QVBoxLayout()
        inner_v.setContentsMargins(16, 12, 16, 12)  # marges internes
        inner_v.addWidget(self.corde_widget)  # ajoute le widget de la corde au layout vertical
        self.string_container.setLayout(inner_v)  # définit le layout du conteneur de la corde

        # informations (utilise QSS #InfoLabel)
        self.info_label = QLabel(
            "1..9,0,-,= → cases 1..12 (dans la maison, près de la frette)  |  Flèches ←/→ : curseur d’attaque (1 % par pas)  |  A/D ou Num4/6 : curseur de note  |  ↑ : pincer"
        )
        self.info_label.setObjectName("InfoLabel")
        self.info_label.setAlignment(Qt.AlignCenter)
        # style via QSS (voir main_style.qss)

        # ici on définit le label de statut (utilise QSS #StatusLabel)
        # c'est ce qu'on utilise pour montrer la position des curseurs et l'état du pincement
        self.status_label = QLabel("Curseur: 0%  |  Attaque: 0%  |  Pincer: —")
        self.status_label.setObjectName("StatusLabel")
        self.status_label.setAlignment(Qt.AlignCenter)
        self._last_pluck = None  # garde l'état du dernier pincement
        self._last_press = None  # garde l'état du dernier "press" (touche W)
        self._pluck_timer = QTimer(self)
        self._pluck_timer.setSingleShot(True)
        self._pluck_timer.timeout.connect(self._clear_pluck)
    # NOTE: 'press' (W) will be active while the key is held; cleared on release
        # timer utilisé enquanto a seta ↑ estiver pressionada (aciona la simulation répétée)
        self._pluck_hold_timer = QTimer(self)
        self._pluck_hold_timer.setInterval(300)  # interval en ms; ajustable
        self._pluck_hold_timer.timeout.connect(self._on_pluck_hold_tick)

        # ça crée le layout principal vertical avec centralisation horizontale du conteneur
        layout = QVBoxLayout()
        # barre supérieure avec titre centré et bouton à droite (conteneur stylisable)
        self.top_bar_widget = QWidget()
        self.top_bar_widget.setObjectName("TopBar")
        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(12, 8, 12, 8)
        # espaceur gauche pour garder le titre parfaitement centré
        self._left_spacer = QWidget()
        self._left_spacer.setFixedSize(44, 44)
        self.settings_button.setFixedSize(44, 44)
        top_bar.addWidget(self._left_spacer, 0, Qt.AlignLeft)
        top_bar.addWidget(self.title_label, 1, Qt.AlignHCenter)
        top_bar.addWidget(self.settings_button, 0, Qt.AlignRight)
        self.top_bar_widget.setLayout(top_bar)
        layout.addWidget(self.top_bar_widget)
        # stretch au-dessus pour aider à centrer verticalement la corde entre la barre supérieure et le pied de page
        layout.addStretch(1)
        hbox = QHBoxLayout()
        hbox.addStretch(1)
        hbox.addWidget(self.string_container, 0, Qt.AlignHCenter)
        hbox.addStretch(1)
        layout.addLayout(hbox)
        # espaceur pour ancrer les étiquettes d'information en bas
        layout.addStretch(1)
        layout.addWidget(self.info_label)
        layout.addWidget(self.status_label)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        # ensure status bar is created in the GUI thread
        self.statusBar()

        # ça permet de capturer les événements clavier dans la fenêtre principale
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFocus()

        # gestion du mouvement continu avec les flèches gauche/droite
        self._arrow_timer = QTimer(self)
        self._arrow_timer.setInterval(33)  # ~30 FPS
        self._arrow_timer.timeout.connect(self._on_arrow_tick)
        self._arrow_direction = 0  # -1 = gauche, +1 = droite
        self._pressed = set()  # ensemble des touches actuellement enfoncées (flèches)

        # --- pont de sinais para respeitar o thread do Qt ---
        class BackendBridge(QObject):
            simStarted = pyqtSignal()
            simFinished = pyqtSignal(str)

        self._bridge = BackendBridge(self)
        self._bridge.simStarted.connect(self._on_sim_started)
        self._bridge.simFinished.connect(self._on_sim_finished)

        # --- contrôleur de simulation du back-end ---
        # allow injection of a SimulationController instance (main process will
        # usually pass one). If not provided, instantiate the controller class
        # (useful when running the GUI standalone for development).
        if sim_ctrl is not None:
            self.sim_ctrl = sim_ctrl
        else:
            sim_settings = SimSettings()
            self.sim_ctrl = SimulationController(sim_settings)
        # callbacks usam sinais (thread-safe)
        self.sim_ctrl.on_started = lambda: self._bridge.simStarted.emit()
        self.sim_ctrl.on_finished = lambda out: self._bridge.simFinished.emit(str(out))

    def _open_settings_dialog(self):
        # ouvre le dialogue des paramètres sous forme de "carte" centrée
        dlg = SettingsDialog(self)
        # centre par rapport à la fenêtre principale
        if self.isVisible():
            geo = self.geometry()
            dlg.move(geo.center() - dlg.rect().center())
        dlg.exec_()

    # ça gère les événements clavier pour interagir avec la corde
    #    1..9,0,-,= → cases 1..12
    #    flèches : 1 % par pas (curseur d'attaque)
    #    ↑ vers la frette de gauche • ↓ vers la frette de droite (attaque)

    def _raw_f_from_pos(self, pos: float) -> float:
        # avec géométrie basée sur nœuds: approximer la frette la plus proche par index de nœud
        # frette i ↔ nœud i. Trouver l'indice du nœud le plus proche et renvoyer en float.
        try:
            fracs = self.corde_widget.node_fracs()
            if not fracs:
                return 0.0
            xf = max(0.0, min(1.0, float(pos)))
            # recherche du plus proche
            best_i, best_d = 0, 1e9
            for i, v in enumerate(fracs[:13]):  # limiter aux 13 premières pour 0..12
                d = abs(v - xf)
                if d < best_d:
                    best_d, best_i = d, i
            return float(best_i)
        except Exception:
            return 0.0

    def _clamp_line(self, line: int) -> int:
        # retourne la frette dans la plage 0..12
        return max(0, min(12, int(line)))

    def _current_house(self) -> int:
        # retourne la maison (0..12) la plus proche de la position actuelle du curseur
        pos = self.corde_widget.cursor_pos
        raw_f = self._raw_f_from_pos(pos)
        if raw_f <= 0:
            return 0
        return max(1, min(12, int(round(raw_f))))

    def _step_fret_line(self, direction: int) -> None:
        # parcoure les lignes de frettes (0..12) pour le CURSEUR DE NOTE
        pos = self.corde_widget.cursor_pos
        cur = int(round(self._raw_f_from_pos(pos)))
        target_line = self._clamp_line(cur + (1 if direction > 0 else -1))
        self.corde_widget.set_cursor_fret_line(target_line)
        self._update_cursor_status()

    # NOTE: Removed Up/Down-specific helpers for the attack cursor (per user request).

    def _step_house_center(self, direction: int) -> None:
        # parcourt les centres des maisons (0..12) pour le CURSEUR DE NOTE
        pos = self.corde_widget.cursor_pos
        centers = [0.0] + [self.corde_widget.house_center_frac(h) for h in range(1, 13)]
        eps = 1e-6

        if direction > 0:
            next_idx = None
            for i, c in enumerate(centers):
                if c > pos + eps:
                    next_idx = i
                    break
            if next_idx is None:
                next_idx = 12
            self.corde_widget.set_cursor_house_center(next_idx)
            self._update_cursor_status(house=next_idx)
        else:
            prev_idx = None
            for i in range(12, -1, -1):
                if centers[i] < pos - eps:
                    prev_idx = i
                    break
            if prev_idx is None:
                prev_idx = 0
            self.corde_widget.set_cursor_house_center(prev_idx)
            self._update_cursor_status(house=prev_idx)

    # NOTE: _step_house_center_strike removed — Up/Down behavior eliminated.

    def _snap_left_line(self) -> None:
        # snap à la frette de gauche (CURSEUR DE NOTE)
        pos = self.corde_widget.cursor_pos
        cur = int(round(self._raw_f_from_pos(pos)))
        target_line = self._clamp_line(max(cur - 1, 0))
        self.corde_widget.set_cursor_fret_line(target_line)
        self._update_cursor_status()

    def _snap_right_line(self) -> None:
        # snap à la frette de droite (CURSEUR DE NOTE)
        pos = self.corde_widget.cursor_pos
        cur = int(round(self._raw_f_from_pos(pos)))
        target_line = self._clamp_line(min(cur + 1, 12))
        self.corde_widget.set_cursor_fret_line(target_line)
        self._update_cursor_status()

    # NOTE: _snap_left_line_strike removed.

    # NOTE: _snap_right_line_strike removed.

    def keyPressEvent(self, event):
        # gère les événements clavier pour interagir avec la corde
        key = event.text().upper()

        qt_key = event.key()

        # navigation par flèches : CURSEUR D'ATTAQUE uniquement (continu via timer)
        if qt_key in (Qt.Key_Right, Qt.Key_Left):
            # ignorer l'auto-répétition, on gère via un timer
            if event.isAutoRepeat():
                return
            # enregistrer la touche enfoncée et démarrer/ajuster le timer
            self._pressed.add(qt_key)
            left = Qt.Key_Left in self._pressed
            right = Qt.Key_Right in self._pressed
            new_dir = 0
            if right and not left:
                new_dir = 1
            elif left and not right:
                new_dir = -1
            self._arrow_direction = new_dir
            if new_dir != 0 and not self._arrow_timer.isActive():
                self._arrow_timer.start()
            if new_dir == 0 and self._arrow_timer.isActive():
                self._arrow_timer.stop()
            return

    # (Up/Down keys removed — no action assigned)

    # ligne supérieure: 1..9,0,-,=  -> cases 1..12 (placer DANS la maison, proche de la frette cible)
        mapping = {
            "'": 0, '1': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6,
            '7': 7, '8': 8, '9': 9, '0': 10, '-': 11, '=': 12
        }
        # ignore les chiffres du pavé numérique pour le mapping des maisons
        if key in mapping and not (event.modifiers() & Qt.KeypadModifier):
            house = mapping[key]
            # positionner le curseur À L'INTÉRIEUR de la maison (entre N-1 et N), proche de la frette N
            # (équivaut à "appuyer" correctement juste avant la frette)
            self.corde_widget.set_cursor_by_fret(house, press_bias=0.9)
            self._update_cursor_status(house=house)
            return

    # CURSEUR DE NOTE: A/D ou pavé numérique 4/6
        if (qt_key in (Qt.Key_A, Qt.Key_D)) or ((qt_key in (Qt.Key_4, Qt.Key_6)) and (event.modifiers() & Qt.KeypadModifier)):
            # A/D toujours; 4/6 uniquement avec le modificateur du pavé numérique
            if qt_key == Qt.Key_A or qt_key == Qt.Key_4:
                self.corde_widget.move_cursor(-0.01)
            elif qt_key == Qt.Key_D or qt_key == Qt.Key_6:
                self.corde_widget.move_cursor(0.01)
            self._update_cursor_status()
            return

    # Flèche HAUT : signale "pincer/attaque" (remplacé Espace)
        if qt_key == Qt.Key_Up:
            # ignorer auto-repeat (mais permettre hold via timer)
            if event.isAutoRepeat():
                return
            # marquer le pincer et démarrer un timer répétitif para hold
            self._last_pluck = "✔"
            self._update_cursor_status()
            # afficher estado temporário imediato
            self._pluck_timer.start(500)
            # démarrer le timer de hold si pas déjà actif
            if not self._pluck_hold_timer.isActive():
                # déclencher immédiatement une première fois
                self._on_pluck_hold_tick()
                self._pluck_hold_timer.start()
            return

        # Touche W : signale un "press" (indicateur séparé)
        if qt_key == Qt.Key_W:
            # ignorar auto-repeat; ativar enquanto W estiver pressionada
            if event.isAutoRepeat():
                return
            self._last_press = "✔"
            self._update_cursor_status()
            # notify backend that press is active
            try:
                # before signalling press True, provide a hint about which node to press
                press_node = None
                try:
                    press_node = self.corde_widget.nearest_node_index(self.corde_widget.cursor_pos)
                except Exception:
                    press_node = None
                payload = {"wall_ts": time.perf_counter()}
                try:
                    if press_node is not None:
                        payload["press_nodes"] = [int(press_node)]
                        payload["press_cursor_pos_percent"] = float(self.corde_widget.cursor_pos) * 100.0
                except Exception:
                    pass
                try:
                    # send a small trigger with press metadata (will be popped by worker)
                    if hasattr(self, 'sim_ctrl') and callable(getattr(self.sim_ctrl, 'trigger', None)):
                        self.sim_ctrl.trigger(**payload)
                except Exception:
                    pass
                # finally toggle the press flag
                if hasattr(self, 'sim_ctrl') and callable(getattr(self.sim_ctrl, 'press', None)):
                    self.sim_ctrl.press(True)
            except Exception:
                pass
            return

        if qt_key == Qt.Key_Escape:
            self.showNormal()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        # gère les événements de relâchement des touches
        qt_key = event.key()
        # ignorer l'auto-répétition
        if event.isAutoRepeat():
            return
        # mettre à jour l'état des flèches pour le timer de mouvement
        if qt_key in (Qt.Key_Left, Qt.Key_Right):
            if qt_key in self._pressed:
                self._pressed.remove(qt_key)
            left = Qt.Key_Left in self._pressed
            right = Qt.Key_Right in self._pressed
            new_dir = 0
            if right and not left:
                new_dir = 1
            elif left and not right:
                new_dir = -1
            self._arrow_direction = new_dir
            if new_dir == 0 and self._arrow_timer.isActive():
                self._arrow_timer.stop()
            elif new_dir != 0 and not self._arrow_timer.isActive():
                self._arrow_timer.start()
            return
        # arrêt du hold timer pour Flèche HAUT si relâchée
        if qt_key == Qt.Key_Up:
            if self._pluck_hold_timer.isActive():
                self._pluck_hold_timer.stop()
            # effacer l'état de pincer
            try:
                self._clear_pluck()
            except Exception:
                pass
            return
        # relâchement de W -> effacer press
        if qt_key == Qt.Key_W:
            try:
                self._clear_press()
                # notify backend that press has been released
                try:
                    # include a release timestamp so worker can map release inside chunk
                    if hasattr(self, 'sim_ctrl') and callable(getattr(self.sim_ctrl, 'trigger', None)):
                        self.sim_ctrl.trigger(press_release_wall_ts=time.perf_counter())
                except Exception:
                    pass
                try:
                    if hasattr(self, 'sim_ctrl') and callable(getattr(self.sim_ctrl, 'press', None)):
                        self.sim_ctrl.press(False)
                except Exception:
                    pass
            except Exception:
                pass
            return
        super().keyReleaseEvent(event)

    def _update_cursor_status(self, house: int | None = None):
        # met à jour le label de statut avec les deux positions de curseur et l'état de pincement
        pos = self.corde_widget.cursor_pos
        s_pos = self.corde_widget.strike_cursor_pos
        nearest = None
        try:
            if 0.0 <= pos < 1.0:
                raw_f = 12 * math.log2(1.0 / max(1e-6, (1.0 - pos)))
                nearest_line = max(0, min(12, int(round(raw_f))))
                nearest = 0 if nearest_line <= 0 else nearest_line
        except Exception:
            pass
        # enrichir com índice de elemento/nó e posição física (nota)
        try:
            node_idx = self.corde_widget.nearest_node_index(pos)
            elem_idx = self.corde_widget.nearest_element_index(pos)
            x_m = self.corde_widget.frac_to_meters(pos)
        except Exception:
            node_idx, elem_idx, x_m = 0, 0, pos

        # enrichir também para o cursor de excitação (attaque)
        try:
            node_idx_s = self.corde_widget.nearest_node_index(s_pos)
            elem_idx_s = self.corde_widget.nearest_element_index(s_pos)
            x_m_s = self.corde_widget.frac_to_meters(s_pos)
        except Exception:
            node_idx_s, elem_idx_s, x_m_s = 0, 0, s_pos

        curseur_txt = None
        if house is not None:
            curseur_txt = f"Curseur {house}"
        elif nearest is not None:
            curseur_txt = f"Curseur: {int(pos*100)}% (≈ fret {nearest})"
        else:
            curseur_txt = f"Curseur: {int(pos*100)}%"

        attaque_txt = f"Attaque: {int(s_pos*100)}%"
        pluck_txt = f"Pincer: {self._last_pluck or '—'}"
        press_txt = f"Press: {self._last_press or '—'}"
        self.status_label.setText(
            f"{curseur_txt}  |  Élément: {elem_idx}  |  Nœud: {node_idx}  |  x≈{x_m:.3f} m  |  "
            f"{attaque_txt}  |  Élément: {elem_idx_s}  |  Nœud: {node_idx_s}  |  x≈{x_m_s:.3f} m  |  {pluck_txt}  |  {press_txt}"
        )

    def _clear_pluck(self):
        # remet l'état de pincer à inactif
        self._last_pluck = None
        self._update_cursor_status()

    def _clear_press(self):
        # remet l'état 'press' à inactif
        self._last_press = None
        self._update_cursor_status()

    def _on_arrow_tick(self):
        # applique un déplacement de 1 % à chaque tick (désormais pour le CURSEUR D'ATTAQUE)
        if self._arrow_direction == 0:
            return
        step = 0.01 * (1 if self._arrow_direction > 0 else -1)
        self.corde_widget.move_strike_cursor(step)
        self._update_cursor_status()

    def _on_pluck_hold_tick(self):
        # appelé périodiquement pendant que la flèche HAUT est maintenue
        try:
            note_pct = float(self.corde_widget.cursor_pos) * 100.0
            pluck_pct = float(self.corde_widget.strike_cursor_pos) * 100.0
            self.sim_ctrl.trigger(
                note_cursor_pos_percent=note_pct,
                pluck_cursor_pos_percent=pluck_pct,
                excited=True,
            )
        except Exception:
            pass

    # --- slots Qt para atualizar UI no thread principal ---
    def _on_sim_started(self) -> None:
        try:
            self.statusBar().showMessage("Simulação iniciada…", 2000)
        except Exception:
            pass

    def _on_sim_finished(self, out_csv_path: str) -> None:
        try:
            self.statusBar().showMessage(f"Simulação concluída: {out_csv_path}", 5000)
        except Exception:
            pass

