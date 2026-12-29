"""video_to_betas: an SMPL body shape for the person in a video."""
import os
import threading

import numpy as np

from dpg_system.node import Node, LoadDialog
from dpg_system.conversion_utils import any_to_float, any_to_int, any_to_list, any_to_string
from dpg_system import betas_from_video as bfv


class VideoToBetasNode(Node):
    """Estimates neutral betas from scattered frames on a background thread,
    then fits them to the male, female or neutral SMPL-H body. The fit alone is quick, so
    changing gender, height or weight, or dropping frames, redoes only that."""

    @staticmethod
    def factory(name, data, args=None):
        return VideoToBetasNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        initial_path = any_to_string(args[0]) if args else ''
        self.samples = None           # result of estimate_betas
        self.kept = None              # which samples are used
        self._job = None              # threading.Event of the running job; set = cancel it

        self.run_input = self.add_input('run', widget_type='button', callback=self.run)
        self.path_input = self.add_input('path', widget_type='text_input', widget_width=240,
                                         default_value=initial_path)
        self.choose_input = self.add_input('choose', widget_type='button', callback=self.choose)
        self.gender_prop = self.add_property('gender', widget_type='combo', default_value='male',
                                             callback=self.fit_changed)
        self.gender_prop.widget.combo_items = ['male', 'female', 'neutral']
        self.height_input = self.add_input('height cm', widget_type='drag_float', default_value=0.0,
                                           callback=self.fit_changed)
        self.weight_input = self.add_input('weight kg', widget_type='drag_float', default_value=0.0,
                                           callback=self.fit_changed)
        self.cancel_input = self.add_input('cancel', widget_type='button', callback=self.cancel)
        self.status_label = self.add_status('')

        self.config_output = self.add_output('config')
        self.betas_output = self.add_output('betas')
        self.info_output = self.add_output('info')
        self.frames_output = self.add_output('frames used')

        self.person_option = self.add_option('person', widget_type='combo', width=100, default_value='tallest')
        self.person_option.widget.combo_items = list(bfv.PERSON_CHOICES)
        self.samples_option = self.add_option('samples', widget_type='drag_int', default_value=40, min=1)
        self.start_option = self.add_option('start seconds', widget_type='drag_float', default_value=0.0, min=0.0)
        self.end_option = self.add_option('end seconds', widget_type='drag_float', default_value=0.0, min=0.0)
        self.folder_option = self.add_option('vibe_data folder', widget_type='text_input', width=240,
                                             default_value='')

        self.message_handlers['drop'] = self.drop_message
        self.message_handlers['keep_all'] = self.keep_all_message

    def choose(self):
        LoadDialog(self, self.path_chosen, extensions=['.mov', '.mp4', '.m4v', '.avi', '.mkv', '.webm'],
                   default_path=os.path.dirname(any_to_string(self.path_input())))

    def path_chosen(self, path):
        self.path_input.set(path)

    # ------------------------------------------------------------ background job

    def run(self):
        if self._job is not None:
            self.status_label.set('already running')
            return
        path = any_to_string(self.path_input()).strip()
        if not path:
            self.status_label.set('no video chosen')
            return
        settings = dict(samples=any_to_int(self.samples_option()),
                        start=any_to_float(self.start_option()), end=any_to_float(self.end_option()),
                        person=any_to_string(self.person_option()),
                        folder=any_to_string(self.folder_option()).strip())
        self._job = threading.Event()
        self.status_label.set('loading models')
        threading.Thread(target=self._work, args=(self._job, path, settings), daemon=True).start()

    def _work(self, job, path, settings):
        # Off the main thread: nothing here may touch a widget or an outlet.
        def progress(found, looked):
            Node.app.queue_main_thread_call(self._progress, job, found, looked, settings['samples'])
        result, error = None, None
        try:
            result = bfv.estimate_betas(path, progress=progress, cancelled=job.is_set, **settings)
        except bfv.Cancelled:
            error = 'cancelled'
        except Exception as e:
            error = 'error: ' + str(e)
        Node.app.queue_main_thread_call(self._done, job, result, error)

    def _progress(self, job, found, looked, wanted):
        if job is self._job and not job.is_set():
            self.status_label.set('%d of %d usable, %d frames looked at' % (found, wanted, looked))

    def _done(self, job, result, error):
        if job is not self._job:        # the node was deleted meanwhile
            return
        self._job = None
        if error is None and job.is_set():
            error = 'cancelled'
        if error is not None:
            self.status_label.set(error)
            return
        self.samples = result
        self.kept = np.ones(len(result['betas']), dtype=bool)
        self.fit_and_send()

    def cancel(self):
        if self._job is not None:
            self._job.set()
            self.status_label.set('cancelling')

    def custom_cleanup(self):
        if self._job is not None:
            self._job.set()
            self._job = None

    # -------------------------------------------------------------- fit and send

    def fit_changed(self):
        if self.samples is not None:
            self.fit_and_send()

    def drop_message(self, message='', args=None):
        """drop <numbers>: leave out frames, by their number in the picture."""
        if self.samples is None:
            return
        kept = self.kept.copy()
        for i in any_to_list(args or []):
            i = any_to_int(i)
            if 0 <= i < len(kept):
                kept[i] = False
        if not kept.any():
            self.status_label.set('cannot drop every frame')
            return
        self.kept = kept
        self.fit_and_send()

    def keep_all_message(self, message='', args=None):
        if self.samples is not None:
            self.kept[:] = True
            self.fit_and_send()

    def fit_and_send(self):
        used = self.samples['betas'][self.kept]
        neutral = np.median(used, axis=0)
        gender = any_to_string(self.gender_prop())
        height, weight = any_to_float(self.height_input()), any_to_float(self.weight_input())
        try:
            fit = bfv.fit_smplh(neutral, gender, height / 100.0, weight,
                                folder=any_to_string(self.folder_option()).strip())
        except Exception as e:
            self.status_label.set('error: ' + str(e))
            return
        betas = fit['betas']
        text = '%d frames: %.1f cm, %.1f kg' % (len(used), fit['height'] * 100, fit['weight'])
        if np.abs(betas).max() > 4:
            text += ' - unusual shape, check height and weight'
        self.status_label.set(text)
        config = {'betas': betas, 'gender': gender}
        if weight > 0:
            config['total_mass'] = weight
        info = {'frames': len(used), 'height_cm': fit['height'] * 100, 'weight_kg': fit['weight'],
                'video_height_cm': fit['video_height'] * 100, 'video_weight_kg': fit['video_weight'],
                'fit_error_mm': fit['error'] * 1000, 'neutral_betas': neutral,
                'spread': used.std(axis=0)}
        self.frames_output.send(bfv.contact_sheet(self.samples['crops'], self.samples['times'], self.kept))
        self.info_output.send(info)
        self.betas_output.send(betas.copy())
        self.config_output.send(config)
