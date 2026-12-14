from genesis.utils.misc import DeprecationError


class Hybrid:
    def __init__(self, *args, **kwargs):
        raise DeprecationError(
            "'gs.materials.Hybrid' has been removed. Please add the rigid entity, then an MPM entity whose morph is "
            "'genesis.utils.morph_generator.link_shell' of its links, and attach the particles to the links with "
            "'gs.options.Particle.attached_link' (see 'examples/tutorials/advanced_soft_skin.py')."
        )
