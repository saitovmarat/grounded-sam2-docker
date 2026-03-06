class DomainError(Exception):
    pass


class ImageDecodingError(DomainError):
    pass


class InferenceError(DomainError):
    pass


class ModelNotLoadedError(DomainError):
    pass