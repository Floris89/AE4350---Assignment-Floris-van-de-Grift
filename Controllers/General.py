from abc import abstractmethod

class Policy:

    @abstractmethod
    def make_decision(self, *arg, **kwargs):
        pass
