from .vm import VM

class FogNode:
    def __init__(self, id, num_vms):
        self.id = id
        self.vms = [VM(id=i) for i in range(num_vms)]

    def get_real_time_parameters(self):
        return [vm.get_state() for vm in self.vms]
