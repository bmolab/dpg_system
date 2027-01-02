"""TEST VERSION: the node smpl_torque_landing, which is smpl_torque with the floor load of smpl_torque_landing.py."""
import os

from dpg_system.node import Node
from dpg_system.smpl_nodes import SMPLTorqueNode
from dpg_system.smpl_torque_landing import LandingSMPLProcessor, RemoteLandingSMPLProcessor


def register_smpl_torque_landing_nodes():
    Node.app.register_node('smpl_torque_landing', SMPLTorqueLandingNode.factory)


class SMPLTorqueLandingNode(SMPLTorqueNode):
    @staticmethod
    def factory(name, data, args=None):
        return SMPLTorqueLandingNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)
        # it differs from smpl_torque only with shared_body, so it opens on that
        for option, value in ((self.contact_method_prop, 'shared_body'), (self.tracker_place_prop, 'belt'),
                              (self.enable_body_contacts_prop, True)):
            option.set_default_value(value)
            option.widget.value = value

    def _contact_places(self, up):
        """Contacts are drawn where the skin of the incoming body is, not at the height of the floor."""
        places = getattr(self.processor, 'contact_places', None)
        if places is None or up == 1:
            return places
        return places[:, [0, 2, 1]] * [1, -1, 1]

    def _make_processor(self):
        """As in smpl_torque, with this version's processor."""
        old, self.processor = self.processor, None
        kwargs = dict(framerate=self.framerate, betas=self.betas, gender=self.gender,
                      total_mass_kg=self.total_mass_prop() or 75.0, exact_mass=True,
                      model_path=os.path.dirname(os.path.abspath(__file__)))
        if isinstance(old, RemoteLandingSMPLProcessor):
            if self.worker_prop() and old.alive:
                try:
                    old.recreate(**kwargs)
                    return old
                except Exception as e:
                    print(f'smpl_torque_landing: worker rebuild failed ({e}); starting a new one')
            old.close()
        if self.worker_prop():
            remote = None
            try:
                remote = RemoteLandingSMPLProcessor(**kwargs)
                remote.wait_ready()
                return remote
            except Exception as e:
                print(f'smpl_torque_landing: worker process failed ({e}); running in-process')
                if remote is not None:
                    remote.close()
        return LandingSMPLProcessor(**kwargs)
