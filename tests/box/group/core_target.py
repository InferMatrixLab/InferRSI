def transform(value):
    return value + 1


class EngineCore:
    _weight_version = "parent"

    def _attach_weight_version(self, outputs):
        for eco in outputs.values():
            eco.weight_version = self._weight_version
