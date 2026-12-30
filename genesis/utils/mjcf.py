import os
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

# Note the importing mujoco with env var `MUJOCO_GL=EGL` forcibly defines `PYOPENGL_PLATFORM=egl`
import mujoco
import trimesh
from PIL import Image
from trimesh.visual.texture import TextureVisuals

import genesis as gs
from genesis.constants import EQUALITY_DATA_SIZE, XACRO_FORMAT
from genesis.ext import urdfpy

from . import geom as gu
from . import mesh as mu
from . import urdf as uu
from .assets import get_asset_path, resolve_asset_path
from .misc import redirect_libc_stderr, unique_rows


MIN_TIMECONST = np.finfo(np.double).eps

# Stack of the thread loading a model in MuJoCo, in bytes
MUJOCO_STACK_SIZE = 64 * 1024**2

# MuJoCo version from which an actuator states an armature and a damping, and a joint a polynomial stiffness and damping
MJ_VERSION_ACTUATOR_PASSIVE = 3007000

# MuJoCo version from which an actuator states a delay
MJ_VERSION_ACTUATOR_DELAY = 3005000

# MuJoCo version from which an actuator may take several controls and give several forces, and a geom may be adhesive or
# move its surface
MJ_VERSION_ACTUATOR_ADDRESS = 3011000

# MuJoCo version from which a spring may yield
MJ_VERSION_SPRING_YIELD = 4000000

# MuJoCo version from which the model states how the parameters of two geoms combine, in place of a weight on each geom
MJ_VERSION_CONTACT_MIXING = 4001000

# Color MuJoCo gives a geom stating none, which leaves the geom to the color of its material
DEFAULT_GEOM_RGBA = (0.5, 0.5, 0.5, 1.0)


def get_model_name(file_path):
    """
    Extract the model name from an MJCF file, if specified.

    The name is extracted from the optional ``<mujoco model="...">`` attribute.

    Reference: https://mujoco.readthedocs.io/en/stable/XMLreference.html#mujoco

    Parameters
    ----------
    file_path : str or Path
        Path to the MJCF file.

    Returns
    -------
    str or None
        The model name, or None if not specified.

    Raises
    ------
    ET.ParseError
        If the file cannot be parsed as XML.
    FileNotFoundError
        If the file does not exist.
    OSError
        If there is an error reading the file.
    """
    try:
        # Inline XML content parses directly; a file path does not and falls back to reading from disk.
        root = ET.fromstring(file_path)
    except ET.ParseError:
        root = ET.parse(get_asset_path(file_path)).getroot()
    if root.tag == "mujoco":
        return root.attrib.get("model")
    return None


def build_model(
    xml,
    discard_visual,
    merge_fixed_links=False,
    exclude_ground_plane=False,
    links_to_keep=(),
):
    if isinstance(xml, (str, Path, urdfpy.URDF)):
        if isinstance(xml, urdfpy.URDF):
            is_urdf_file = True
            # An in-memory model resolves its relative mesh paths against the working directory, as the URDF pass does
            # (see parse_urdf in urdf.py), so that both passes read the same files.
            asset_path = os.getcwd()
            root = xml.to_xml()
            mjcf = ET.SubElement(root, "mujoco")
        else:
            # Make sure that it is pointing to a valid XML content (either file path or string)
            path = resolve_asset_path(xml)
            is_valid_path = False
            try:
                if path is not None:
                    xml = ET.parse(path)
                    is_valid_path = True
                else:
                    xml = ET.fromstring(xml)
            except ET.ParseError:
                gs.raise_exception_from(f"'{xml}' is not a valid XML file path or string.")

            # Best guess for the search path
            asset_path = os.path.dirname(path) if is_valid_path else os.getcwd()

            # Detect whether it is a URDF file or a Mujoco MJCF file. `ET.parse` yields an ElementTree, while
            # `ET.fromstring` (inline XML content) yields the root Element directly.
            root = xml.getroot() if isinstance(xml, ET.ElementTree) else xml
            is_urdf_file = root.tag == "robot"
            mjcf = ET.SubElement(root, "mujoco") if is_urdf_file else root

        # An attached model is a document of its own, with its own directories and defaults. It goes through the same
        # processing as the model attaching it, and is handed over to MuJoCo by content rather than by path.
        attached_models = {}
        documents = [(mjcf, asset_path)]
        while documents:
            document, document_dir = documents.pop()

            # Parse all included sub-models recursively
            root_parent_stack = [(document, Path(""))]
            while root_parent_stack:
                xml_root, parent_path = root_parent_stack.pop()
                for elem in tuple(xml_root.findall("include")):
                    include_path = parent_path / elem.attrib["file"]
                    include_root = ET.parse(Path(document_dir) / include_path).getroot()
                    # Mesh and model file paths in the included file are relative to that file's directory, whereas
                    # meshdir points at the top-level model, so rewrite them to stay valid once inlined. Only <asset>
                    # meshes reference a file; a <mesh> under <default> is a default class setting attributes (e.g.
                    # maxhullvert) and a vertex mesh under <asset> is procedural, both carrying no file to rewrite.
                    for tag in ("mesh", "model"):
                        for include_elem in include_root.findall(f".//asset/{tag}[@file]"):
                            if include_elem.attrib["file"]:
                                include_elem.attrib["file"] = str(include_path.parent / include_elem.attrib["file"])
                    for child in include_root:
                        document.append(child)
                    document.remove(elem)
                    root_parent_stack.append((include_root, include_path))

            # Make sure compiler options are defined
            compiler = document.find("compiler")
            if compiler is None:
                compiler = ET.SubElement(document, "compiler")

            # Set absolute asset search directories (omitted meshdir/texturedir inherit assetdir in MuJoCo)
            assetdir = str(Path(document_dir) / compiler.attrib.get("assetdir", ""))
            compiler.attrib["assetdir"] = assetdir
            for name in ("meshdir", "texturedir"):
                compiler.attrib[name] = (
                    str(Path(document_dir) / compiler.attrib[name]) if name in compiler.attrib else assetdir
                )

            # MuJoCo records the path of a mesh file as the model states it, relative to the meshdir. Resolving it
            # against the meshdir as MuJoCo does lets each geom record the file it is loaded from (see 'mu.MjcfAsset').
            for elem in document.findall(".//asset/mesh[@file]"):
                if elem.attrib["file"]:
                    elem.attrib["file"] = str(Path(compiler.attrib["meshdir"]) / elem.attrib["file"])

            # Set default constraint solver time constant.
            # Note that these default options are ignored when parsing URDF files.
            default = document.find("default")
            if default is None:
                default = ET.SubElement(document, "default")
            for group_name, params_name in (
                ("geom", ("solref",)),
                ("joint", ("solreflimit", "solreffriction")),
                ("equality", ("solref",)),
            ):
                group = default.find(group_name)
                if group is None:
                    group = ET.SubElement(default, group_name)
                for param_name in params_name:
                    # 0.0 cannot be used because it is considered as an error, so that it will fallback to the original
                    # default value...
                    group.attrib.setdefault(param_name, str(MIN_TIMECONST))

            for elem in document.findall(".//asset/model[@file]"):
                model_path = Path(document_dir) / elem.attrib["file"]
                elem.attrib["file"] = str(model_path)
                if str(model_path) not in attached_models:
                    model_root = ET.parse(model_path).getroot()
                    attached_models[str(model_path)] = model_root
                    if model_root.tag == "mujoco":
                        documents.append((model_root, model_path.parent))

        # Must pre-process URDF to overwrite default Mujoco compile flags
        if is_urdf_file:
            compiler = mjcf.find("compiler")
            robot = urdfpy.URDF._from_xml(root, root, asset_path)

            # Merge fixed links if requested
            if merge_fixed_links:
                robot = uu.merge_fixed_links(robot, links_to_keep)
                root = robot.to_xml()
                root.append(mjcf)

            # Enforce some compiler options
            compiler.attrib |= dict(
                fusestatic="false",
                strippath="false",
                inertiafromgeom="false",
                balanceinertia="false",
                discardvisual="true" if discard_visual else "false",
                autolimits="true",
            )

            # MuJoCo rejects a moving body whose mass or inertia is below 'mjMINVAL'. Bounding both at that value keeps
            # a zero or missing inertial compilable, and the placeholder is discarded below.
            compiler.attrib |= dict(
                boundmass=str(mujoco.mjMINVAL),
                boundinertia=str(mujoco.mjMINVAL),
            )

            # Resolve relative mesh paths
            for elem in root.findall(".//mesh"):
                mesh_path = elem.get("filename")
                if mesh_path.startswith("package://"):
                    mesh_path = mesh_path[10:]
                # Beware symlinks must NOT be resolved, otherwise it may break the file extension, which is used by
                # Mujoco MJCF parser to determine how to load mesh files.
                elem.set("filename", str(Path(asset_path) / mesh_path))

        with open(os.devnull, "w") as stderr, redirect_libc_stderr(stderr):
            # Parse updated URDF file as a string
            data = ET.tostring(root, encoding="utf8")

            # MuJoCo recurses once per level of nested bodies, which overflows the default stack of the main thread on
            # Windows and kills the process. A thread of its own gets a stack holding the deepest XML MuJoCo accepts.
            default_stack_size = threading.stack_size(MUJOCO_STACK_SIZE)
            models_data = {path: ET.tostring(model_root) for path, model_root in attached_models.items()}
            executor = ThreadPoolExecutor(max_workers=1)
            try:
                spec = executor.submit(mujoco.MjSpec.from_string, data, include=models_data).result()
            finally:
                threading.stack_size(default_stack_size)

            # Drop ground planes authored directly under the worldbody so a model that embeds its own floor can be
            # loaded into a scene that already provides a ground. Removing the source geoms before compilation leaves
            # planes authored under child bodies untouched, even when the compiler fuses them into the worldbody.
            if not is_urdf_file and exclude_ground_plane:
                for geom in tuple(spec.worldbody.geoms):
                    if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
                        spec.delete(geom)

            # Links are referred to by name from here on, so a body without any takes a unique one
            bodies_name = {body.name for body in spec.bodies}
            for i_l, body in enumerate(spec.bodies):
                if not body.name:
                    name = f"body_{i_l}"
                    while name in bodies_name:
                        name = f"{name}_"
                    body.name = name
                    bodies_name.add(name)

            # The density and the mass a geom of an MJCF states are gone once compiled, so they are carried as user data
            if not is_urdf_file:
                spec.nuser_geom = 2
                for geom in spec.geoms:
                    geom.userdata = (geom.density, geom.mass)

            with executor:
                mj = executor.submit(spec.compile).result()

            # Two values of opposite signs mix the two forms of 'solref' (see 'gu.func_sol_stiffness_damping'). MuJoCo
            # replaces such a pair by its own default at every step.
            is_solref_mixed = False
            for solref in (mj.geom_solref, mj.jnt_solref, mj.dof_solref, mj.eq_solref):
                mixed_mask = (solref[:, 0] > 0.0) != (solref[:, 1] > 0.0)
                solref[mixed_mask] = (0.02, 1.0)
                is_solref_mixed |= mixed_mask.any()
            if is_solref_mixed:
                gs.logger.warning(
                    "(MJCF) The model states a 'solref' whose two values have opposite signs. The default of MuJoCo "
                    "(0.02 1) is used instead."
                )

            # Special treatment for URDF
            if is_urdf_file:
                # Discard placeholder inertias that were used to avoid parsing failure
                for link in robot.links:
                    inertial = link.inertial
                    mass = (inertial.mass or 0.0) if inertial is not None else 0.0
                    is_inertia_defined = inertial is not None and np.linalg.norm(inertial.inertia, np.inf) > 0.0
                    if mass > 0.0 and is_inertia_defined:
                        continue
                    body = mj.body(link.name)
                    body.mass[:] = mass
                    # Keep non-zero authored inertia with invalid diagonal so the consistency check reports it
                    if not is_inertia_defined:
                        body.inertia[:] = 0.0
                    # invweight0 derives from placeholder mass and inertia; zero triggers recomputation
                    body.invweight0[:] = 0.0

                # Set default constraint solver time constant
                mj.jnt_solref[:, 0] = MIN_TIMECONST
                mj.geom_solref[:, 0] = MIN_TIMECONST
                mj.eq_solref[:, 0] = MIN_TIMECONST
    elif isinstance(xml, mujoco.MjModel):
        mj = xml
    else:
        gs.raise_exception(f"'{xml}' is not a valid MJCF or URDF file.")

    return mj


def parse_xml(morph, surface, rigid_options=None):
    # Always merge fixed links unless explicitly asked not to do so
    merge_fixed_links, links_to_keep = False, ()
    if isinstance(morph, (gs.morphs.URDF, gs.morphs.Drone)):
        merge_fixed_links = morph.merge_fixed_links
        links_to_keep = morph.links_to_keep

    # Build model from XML (either URDF or MJCF). A XACRO file is expanded into its URDF model here, by the parser
    # reading it, so that the morph keeps the file provided by the user: an option holds what it was created with, and
    # the expanded model is only ever read by the parsers.
    exclude_ground_plane = isinstance(morph, gs.morphs.MJCF) and morph.exclude_ground_plane
    file = uu.load_xacro(morph.file, morph.xacro_args) if morph.is_format(XACRO_FORMAT) else morph.file
    mj = build_model(
        file,
        not morph.visualization,
        merge_fixed_links,
        exclude_ground_plane,
        links_to_keep,
    )

    # We have another more informative warning later so we suppress this one
    # gs.logger.warning(f"(MJCF) Approximating tendon by joint actuator for `{j_info['name']}`")
    # if mj.ntendon:
    #     gs.logger.warning("(MJCF) Tendon not supported")

    # Parse all geometries grouped by parent joint (or world)
    links_g_infos = parse_geoms(mj, morph.scale, surface, file)

    # Every link of an MJCF states its inertial, so the density and the mass of its geoms only serve to recompute it.
    # Leaving them out otherwise lets geoms that differ by nothing else fuse in post-processing.
    if not morph.recompute_inertia:
        for g_info in chain.from_iterable(links_g_infos):
            g_info.pop("density", None)
            g_info.pop("mass", None)

    # Parse all bodies (links and joints)
    l_infos, links_j_infos = parse_links(mj, morph.scale)

    # Every body pair excluded from collision is recorded on the link of its first body, naming the second. A body
    # without geometry has nothing to collide, and leaving it out spares the geometry-less world link removed later on.
    for exclude_signature in mj.exclude_signature:
        i_l1, i_l2 = exclude_signature >> 16, exclude_signature & 0xFFFF
        if mj.body_geomnum[i_l1] and mj.body_geomnum[i_l2]:
            l_infos[i_l1].setdefault("contact_exclusions", []).append(l_infos[i_l2]["name"])

    # Re-order kinematic tree info
    l_infos, links_j_infos, links_g_infos, _ = uu.order_links_depth_first(l_infos, links_j_infos, links_g_infos)

    # Parsing all equality constraints
    eqs_info = parse_equalities(mj, morph.scale)

    is_frictionloss = mj.dof_frictionloss > 0.0
    joints_sol_params = np.concatenate((mj.jnt_solref, mj.jnt_solimp), axis=-1)
    dofs_sol_params = np.concatenate((mj.dof_solref, mj.dof_solimp), axis=-1)
    # A joint carries the compensation of its whole subtree. Every parent precedes its children.
    has_bodies_gravcomp = np.abs(mj.body_gravcomp) > 0.0
    for i_l in range(mj.nbody - 1, 0, -1):
        has_bodies_gravcomp[mj.body_parentid[i_l]] |= has_bodies_gravcomp[i_l]
    is_actuators_supported = mj.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
    # The two frames in which a joint transmission may state its gear coincide on a single axis alone
    in_parent_mask = mj.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINTINPARENT
    is_actuators_supported[in_parent_mask] = np.isin(
        mj.jnt_type[mj.actuator_trnid[in_parent_mask, 0]], (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    )
    tendon_mask = mj.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON
    is_actuators_supported[tendon_mask] = (
        mj.wrap_type[mj.tendon_adr[mj.actuator_trnid[tendon_mask, 0]]] == mujoco.mjtWrap.mjWRAP_JOINT
    )
    ignored_flags = (
        mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        | mujoco.mjtDisableBit.mjDSBL_EQUALITY
        | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS
        | mujoco.mjtDisableBit.mjDSBL_LIMIT
        | mujoco.mjtDisableBit.mjDSBL_CONTACT
        | mujoco.mjtDisableBit.mjDSBL_SPRING
        | mujoco.mjtDisableBit.mjDSBL_DAMPER
        | mujoco.mjtDisableBit.mjDSBL_GRAVITY
        | mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL
        | mujoco.mjtDisableBit.mjDSBL_ACTUATION
    )
    ignored_features = {
        "contact pairs": mj.npair > 0,
        "contact margin and gap": mj.geom_margin.any() or mj.geom_gap.any(),
        "limits of ball joints": (mj.jnt_limited & (mj.jnt_type == mujoco.mjtJoint.mjJNT_BALL)).any(),
        "solver parameters of joint friction": not np.allclose(
            dofs_sol_params[is_frictionloss], joints_sol_params[mj.dof_jntid[is_frictionloss]]
        ),
        "gravity compensation through the actuators": (mj.jnt_actgravcomp & has_bodies_gravcomp[mj.jnt_bodyid]).any(),
        "springs, dampers, armature, friction and limits of tendons": any(
            tendons_value.any()
            for tendons_value in (
                mj.tendon_stiffness,
                mj.tendon_damping,
                mj.tendon_armature,
                mj.tendon_frictionloss,
                mj.tendon_limited,
                mj.tendon_actfrclimited,
            )
        ),
        "actuators on anything but joints and fixed tendons, or in the parent frame of a ball or free joint": not (
            is_actuators_supported.all()
        ),
        "disabled actuator groups": mj.opt.disableactuator > 0,
        "fluid forces": mj.opt.density > 0.0 or mj.opt.viscosity > 0.0,
        "flexible bodies": mj.nflex > 0,
        "mocap bodies": mj.nmocap > 0,
        "gravity": not np.allclose(mj.opt.gravity, (0.0, 0.0, -9.81)),
        "flags disabling a part of the dynamics": mj.opt.disableflags & ignored_flags > 0,
        "override of the contact parameters": mj.opt.enableflags & mujoco.mjtEnableBit.mjENBL_OVERRIDE > 0,
        "reflectance of materials": mj.mat_reflectance.any(),
    }
    if mujoco.mj_version() >= MJ_VERSION_ACTUATOR_PASSIVE:
        ignored_features |= {
            "polynomial stiffness and damping": any(
                values.any()
                for values in (
                    mj.jnt_stiffnesspoly,
                    mj.dof_dampingpoly,
                    mj.actuator_dampingpoly,
                    mj.tendon_stiffnesspoly,
                    mj.tendon_dampingpoly,
                )
            ),
        }
    if mujoco.mj_version() >= MJ_VERSION_ACTUATOR_DELAY:
        ignored_features["actuator delay"] = mj.actuator_delay.any()
    if mujoco.mj_version() >= MJ_VERSION_ACTUATOR_ADDRESS:
        ignored_features["adhesion and surface velocity of geoms"] = mj.flg_adhesion or mj.flg_surfacevel
    if mujoco.mj_version() >= MJ_VERSION_SPRING_YIELD:
        ignored_features["yield of springs"] = mj.nplastic > 0
    if mujoco.mj_version() >= MJ_VERSION_CONTACT_MIXING:
        ignored_features["mixing rules of the contact parameters"] = (
            mj.opt.fricmix != mujoco.mjtFricMix.mjFRICMIX_MAX or mj.opt.solmix != mujoco.mjtSolMix.mjSOLMIX_AVERAGE
        )
    ignored_features_name = [name for name, is_stated in ignored_features.items() if is_stated]
    if ignored_features_name:
        gs.logger.warning(f"(MJCF) The model states features that are ignored: {', '.join(ignored_features_name)}.")

    # Friction features the model declares but the rigid options leave disabled parse to inert values; warn so their
    # absence in the simulation is no surprise. A kinematic entity has no contact, and the secondary URDF parse gives no
    # options since its compiled model only carries MuJoCo defaults.
    if isinstance(rigid_options, gs.options.RigidOptions):
        if mj.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and rigid_options.friction_cone != gs.friction_cone.elliptic:
            gs.logger.warning(
                "(MJCF) The model declares the elliptic friction cone; set 'friction_cone' to "
                "'gs.friction_cone.elliptic' to honor it."
            )
        if rigid_options.impratio is None and not np.allclose(mj.opt.impratio, 1.0):
            gs.logger.info(
                f"(MJCF) The model declares a friction-to-normal impedance ratio of {mj.opt.impratio:0.6g}; set "
                "'impratio' to honor it."
            )
        geoms_max_condim = mj.geom_condim.max() if mj.ngeom else 3
        if geoms_max_condim >= 4 and not rigid_options.enable_torsional_friction:
            gs.logger.warning(
                "(MJCF) The model declares torsional friction (geom condim >= 4); enable "
                "'enable_torsional_friction' to honor the parsed coefficients."
            )
        if geoms_max_condim >= 6 and not rigid_options.enable_rolling_friction:
            gs.logger.warning(
                "(MJCF) The model declares rolling friction (geom condim >= 6); enable "
                "'enable_rolling_friction' to honor the parsed coefficients."
            )

    return l_infos, links_j_infos, links_g_infos, eqs_info


def parse_link(mj, i_l, scale):
    # mj.body
    l_info = dict()

    name_start = mj.name_bodyadr[i_l]
    l_info["name"], *_ = mj.names[name_start:].decode("utf-8").split("\x00")

    l_info["pos"] = mj.body_pos[i_l]
    l_info["quat"] = mj.body_quat[i_l]
    l_info["inertial_pos"] = mj.body_ipos[i_l]
    l_info["inertial_quat"] = mj.body_iquat[i_l]
    l_info["inertial_i"] = np.diag(mj.body_inertia[i_l])
    l_info["inertial_mass"] = float(mj.body_mass[i_l])
    l_info["gravity_compensation"] = float(mj.body_gravcomp[i_l])
    if mj.body_parentid[i_l] == i_l:
        l_info["parent_idx"] = -1
    else:
        l_info["parent_idx"] = int(mj.body_parentid[i_l])
    l_info["root_idx"] = int(mj.body_rootid[i_l])
    # FIXME: MuJoCo 3.10 weighs a childless body sliding on the world along its own axes as 1 / mass, leaving out the
    # armature and the two locked axes its general J M^-1 J^T path accounts for, so those weights are recomputed at build.
    is_simple_slider = mj.body_simple[i_l] == 2
    l_info["invweight"] = np.full((2,), -1.0) if is_simple_slider else mj.body_invweight0[i_l]

    jnt_adr = mj.body_jntadr[i_l]
    jnt_num = mj.body_jntnum[i_l]

    j_infos = []
    for i_j in range(jnt_adr, jnt_adr + max(jnt_num, 1)):
        j_info = dict()

        # Parsing joint type
        mj_type = mj.jnt_type[i_j] if i_j != -1 else None
        if mj_type is None:
            gs_type = gs.JOINT_TYPE.FIXED
            n_qs, n_dofs = 0, 0
        elif mj_type == mujoco.mjtJoint.mjJNT_FREE:
            gs_type = gs.JOINT_TYPE.FREE
            n_qs, n_dofs = 7, 6
        elif mj_type == mujoco.mjtJoint.mjJNT_HINGE:
            gs_type = gs.JOINT_TYPE.REVOLUTE
            n_qs, n_dofs = 1, 1
        elif mj_type == mujoco.mjtJoint.mjJNT_SLIDE:
            gs_type = gs.JOINT_TYPE.PRISMATIC
            n_qs, n_dofs = 1, 1
        elif mj_type == mujoco.mjtJoint.mjJNT_BALL:
            gs_type = gs.JOINT_TYPE.SPHERICAL
            n_qs, n_dofs = 4, 3
        else:
            gs.raise_exception(f"Unsupported MJCF joint type: {mj_type}")
        j_info["type"], j_info["n_qs"], j_info["n_dofs"] = gs_type, n_qs, n_dofs

        # Parsing joint parameters that are type-agnostic
        mj_dof_offset = mj.jnt_dofadr[i_j] if i_j != -1 else 0
        mj_qpos_offset = mj.jnt_qposadr[i_j] if i_j != -1 else 0
        if i_j == -1:
            j_info["name"] = l_info["name"]
            j_info["pos"] = np.array([0.0, 0.0, 0.0])
        else:
            name_start = mj.name_jntadr[i_j]
            joint_name, *_ = mj.names[name_start:].decode("utf-8").split("\x00")
            if not joint_name:
                joint_name = l_info["name"]
            j_info["name"] = joint_name
            j_info["pos"] = mj.jnt_pos[i_j]
        j_info["quat"] = np.array([1.0, 0.0, 0.0, 0.0])
        j_info["init_qpos"] = np.array(mj.qpos0[mj_qpos_offset : (mj_qpos_offset + n_qs)])
        j_info["dofs_damping"] = mj.dof_damping[mj_dof_offset : (mj_dof_offset + n_dofs)]
        if is_simple_slider:
            j_info["dofs_invweight"] = np.full((n_dofs,), -1.0)
        else:
            j_info["dofs_invweight"] = mj.dof_invweight0[mj_dof_offset : (mj_dof_offset + n_dofs)]
        j_info["dofs_armature"] = mj.dof_armature[mj_dof_offset : (mj_dof_offset + n_dofs)]
        j_info["dofs_frictionloss"] = mj.dof_frictionloss[mj_dof_offset : (mj_dof_offset + n_dofs)]
        if mj.njnt > 0:
            mj_jnt_offset = i_j if i_j != -1 else 0
            j_info["sol_params"] = np.concatenate((mj.jnt_solref[mj_jnt_offset], mj.jnt_solimp[mj_jnt_offset]))
        else:
            j_info["sol_params"] = gu.default_solver_params()  # Placeholder. It will not be used anyway.

        j_info["dofs_rest_pos"] = np.zeros((n_dofs,))

        # Parsing joint parameters that are type-specific
        mj_stiffness = mj.jnt_stiffness[i_j] if i_j != -1 else 0.0
        mj_is_limited = mj.jnt_limited[i_j] == 1 if i_j != -1 else False
        if gs_type == gs.JOINT_TYPE.FIXED:
            j_info["dofs_motion_ang"] = np.zeros((0, 3))
            j_info["dofs_motion_vel"] = np.zeros((0, 3))
            j_info["dofs_limit"] = np.zeros((0, 2))
            j_info["dofs_stiffness"] = np.zeros((0))
        elif gs_type == gs.JOINT_TYPE.FREE:
            if mj_stiffness > 0.0:
                gs.raise_exception("(MJCF) Joint stiffness not supported for free joints")

            j_info["dofs_motion_ang"] = np.eye(6, 3, -3)
            j_info["dofs_motion_vel"] = np.eye(6, 3)
            j_info["dofs_limit"] = np.tile([-np.inf, np.inf], (6, 1))
            j_info["dofs_stiffness"] = np.zeros(6)
            j_info["init_qpos"][:3] *= scale
        elif gs_type == gs.JOINT_TYPE.SPHERICAL:
            j_info["dofs_motion_ang"] = np.eye(3)
            j_info["dofs_motion_vel"] = np.zeros((3, 3))
            j_info["dofs_limit"] = np.tile([-np.inf, np.inf], (3, 1))
            j_info["dofs_stiffness"] = np.full((3,), mj_stiffness)
        else:
            mj_axis = mj.jnt_axis[i_j]
            mj_limit = mj.jnt_range[i_j] if mj_is_limited else np.array([-np.inf, np.inf])
            j_info["limit_margin"] = float(mj.jnt_margin[i_j])
            j_info["dofs_rest_pos"][0] = mj.qpos_spring[mj_qpos_offset] - mj.qpos0[mj_qpos_offset]

            if gs_type == gs.JOINT_TYPE.REVOLUTE:
                j_info["dofs_motion_ang"] = np.array([mj_axis])
                j_info["dofs_motion_vel"] = np.zeros((1, 3))
                j_info["dofs_limit"] = np.array([mj_limit])
                j_info["dofs_stiffness"] = np.array([mj_stiffness])
            else:  # gs_type == gs.JOINT_TYPE.PRISMATIC:
                j_info["dofs_motion_ang"] = np.zeros((1, 3))
                j_info["dofs_motion_vel"] = np.array([mj_axis])
                j_info["dofs_limit"] = np.array([mj_limit]) * scale
                j_info["dofs_stiffness"] = np.array([mj_stiffness])
                j_info["init_qpos"] *= scale
                j_info["limit_margin"] *= scale
                j_info["dofs_rest_pos"] *= scale

        # Parsing actuator parameters.
        # MuJoCo general actuator model (gaintype=FIXED, biastype=AFFINE), with length = lever * pos:
        #   force = moment * (gainprm[0] * ctrl + biasprm[0] + biasprm[1] * length + biasprm[2] * length_dot)
        # See: https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-general
        j_info["dofs_act_gain"] = np.zeros((n_dofs,), dtype=gs.np_float)
        j_info["dofs_act_bias"] = np.zeros((n_dofs, 3), dtype=gs.np_float)
        j_info["dofs_ctrl_range"] = np.tile([-np.inf, np.inf], (n_dofs, 1))

        # The controls and the forces of the actuators have their own indices, since an actuator may have several of each
        if mujoco.mj_version() >= MJ_VERSION_ACTUATOR_ADDRESS:
            actuators_ctrl_idx, actuators_out_idx = mj.actuator_ctrladr, mj.actuator_outadr
        else:
            actuators_ctrl_idx = actuators_out_idx = np.arange(mj.nu)

        # Every actuator driving the joint, with the force it applies on the joint per unit of its own force and the
        # change of its length per unit of joint displacement
        transmissions = []
        if i_j != -1:
            trn_types = [mujoco.mjtTrn.mjTRN_JOINT]
            if n_dofs == 1:
                trn_types.append(mujoco.mjtTrn.mjTRN_JOINTINPARENT)
            joint_mask = (mj.actuator_trnid[:, 0] == i_j) & np.isin(mj.actuator_trntype, trn_types)
            for i_a in np.flatnonzero(joint_mask):
                gear = mj.actuator_gear[actuators_out_idx[i_a], :n_dofs]
                transmissions.append((i_a, gear, gear))
            for i_a in np.flatnonzero(mj.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON):
                i_t = mj.actuator_trnid[i_a, 0]
                wraps = slice(mj.tendon_adr[i_t], mj.tendon_adr[i_t] + mj.tendon_num[i_t])
                if i_j not in mj.wrap_objid[wraps][mj.wrap_type[wraps] == mujoco.mjtWrap.mjWRAP_JOINT]:
                    continue
                # The joints of a tendon are assumed to move together, each by the same displacement along its own
                # coefficient, so that the length of the tendon follows from the position of any of them. It is exact
                # for a single joint, and for joints that an equality or the symmetry of a gripper keeps so. A tendon
                # may list a joint several times.
                joints_idx, coefs_joint_idx = np.unique(mj.wrap_objid[wraps], return_inverse=True)
                coefs = np.bincount(coefs_joint_idx, weights=mj.wrap_prm[wraps])
                coef = coefs[joints_idx == i_j]
                if len(coefs) > 1:
                    gs.logger.warning(f"(MJCF) Approximating tendon by joint actuator for `{j_info['name']}`")
                gear = mj.actuator_gear[actuators_out_idx[i_a], :1]
                transmissions.append((i_a, gear * coef, gear * np.sign(coef) * np.abs(coefs).sum()))

        # An actuator whose force is no affine function of its control and its state is left out, since its parameters
        # mean nothing in the model above
        actuators = []
        for i_a, moment, lever in transmissions:
            # An actuator that applies no force must not take the target of the joint from another one
            if not moment.any():
                continue
            gaintype, biastype = mujoco.mjtGain(mj.actuator_gaintype[i_a]), mujoco.mjtBias(mj.actuator_biastype[i_a])
            if gaintype != mujoco.mjtGain.mjGAIN_FIXED or biastype not in (
                mujoco.mjtBias.mjBIAS_NONE,
                mujoco.mjtBias.mjBIAS_AFFINE,
            ):
                gs.logger.warning(
                    f"(MJCF) Actuator '{mj.actuator(i_a).name}' ignored on joint '{j_info['name']}': gain of type "
                    f"'{gaintype.name}' and bias of type '{biastype.name}' not supported."
                )
                continue
            if mj.actuator_dyntype[i_a] != mujoco.mjtDyn.mjDYN_NONE:
                gs.logger.warning(
                    f"(MJCF) Internal dynamics of actuator '{mj.actuator(i_a).name}' ignored: its control is used "
                    "directly as its activation."
                )
            if n_dofs > 1 and biastype == mujoco.mjtBias.mjBIAS_AFFINE:
                gs.logger.warning(
                    f"(MJCF) The feedback of actuator '{mj.actuator(i_a).name}' applies on each axis of joint "
                    f"'{j_info['name']}' separately, a target rotation being given by its Euler angles."
                )
            actuators.append((i_a, moment, lever))
        if not actuators and gs_type not in (gs.JOINT_TYPE.FIXED, gs.JOINT_TYPE.FREE):
            gs.logger.debug(f"(MJCF) No actuator found for joint `{j_info['name']}`")

        # The length of an actuator on a free joint is constant, so its position feedback is a constant force
        has_pos_feedback = (np.abs(mj.actuator_biasprm[:, 1]) >= mujoco.mjMINVAL) & (gs_type != gs.JOINT_TYPE.FREE)

        # A joint takes a single target, that of its position feedback when it has one. The feedback of the other
        # actuators still applies, as under a control of zero.
        actuators.sort(key=lambda actuator: not has_pos_feedback[actuator[0]])
        if len(actuators) > 1:
            gs.logger.warning(
                f"(MJCF) Joint '{j_info['name']}' has {len(actuators)} actuators. A position target drives "
                f"'{mj.actuator(actuators[0][0]).name}' alone, with the control of the others at zero (or at the bound "
                "of their control range closest to it), and the force of the joint is clamped to the sum of their "
                "ranges."
            )

        # The bounds on the actuator force of the joint compose in the order MuJoCo clamps: a motor's control range,
        # the actuator's own force range, both through the transmission, and then, once the actuators are summed, the
        # joint-level 'actuatorfrcrange' clamping whatever drives the joint. An axis without actuator is unbounded.
        is_driven = np.any([np.abs(moment) > 0.0 for _, moment, _ in actuators], axis=0)
        dofs_force_range = np.where(np.broadcast_to(is_driven, (n_dofs,))[:, None], 0.0, [-np.inf, np.inf])
        length_scale = scale if gs_type == gs.JOINT_TYPE.PRISMATIC else 1.0
        for i, (i_a, moment, lever) in enumerate(actuators):
            gain, bias = mj.actuator_gainprm[i_a, 0], mj.actuator_biasprm[i_a, :3].copy()
            i_ctrl = actuators_ctrl_idx[i_a]
            is_ctrl_limited = mj.actuator_ctrllimited[i_ctrl]
            ctrl_range = mj.actuator_ctrlrange[i_ctrl] if is_ctrl_limited else np.array([-np.inf, np.inf])
            is_motor = mj.actuator_biastype[i_a] == mujoco.mjtBias.mjBIAS_NONE
            if is_motor:
                bias[:] = 0.0
            # Positions and position targets are relative to the neutral position of the joint, and the length and the
            # control of the actuator are absolute.
            length0 = mj.actuator_length0[actuators_out_idx[i_a]]
            bias[0] += bias[1] * length0 * length_scale
            if not has_pos_feedback[i_a]:
                bias[1] = 0.0
            if i == 0:
                j_info["dofs_act_gain"][:] = moment * gain * scale**3
                if has_pos_feedback[i_a]:
                    bias[0] += gain * length0 * length_scale
                    ctrl_range = ctrl_range - length0
                if not is_motor:
                    j_info["dofs_ctrl_range"][:] = ctrl_range * length_scale
            else:
                bias[0] += gain * np.clip(0.0, *ctrl_range) * (length_scale if has_pos_feedback[i_a] else 1.0)
            dofs_bias = moment[:, None] * bias
            dofs_bias[:, 1:] *= lever[:, None]
            j_info["dofs_act_bias"] += dofs_bias * scale**3

            force_range = np.array([-np.inf, np.inf])
            if is_motor and is_ctrl_limited:
                # A negative gain swaps the bounds
                force_range = np.sort(gain * ctrl_range)
            if mj.actuator_forcelimited[i_a]:
                # Clamping the bounds themselves composes the clamps: overlapping ranges intersect, and a range lying
                # past the previous one collapses the force onto its nearest bound, as clamping twice does.
                force_range = np.clip(force_range, *mj.actuator_forcerange[i_a])
            is_driven = np.abs(moment) > 0.0
            dofs_force_range[is_driven] += np.sort(moment[is_driven, None] * force_range, axis=-1)

            if mujoco.mj_version() >= MJ_VERSION_ACTUATOR_PASSIVE:
                j_info["dofs_armature"] = j_info["dofs_armature"] + moment * lever * mj.actuator_armature[i_a]
                j_info["dofs_damping"] = j_info["dofs_damping"] + moment * lever * mj.actuator_damping[i_a]

        if i_j != -1 and mj.jnt_actfrclimited[i_j]:
            dofs_force_range = np.clip(dofs_force_range, *mj.jnt_actfrcrange[i_j])
        j_info["dofs_force_range"] = dofs_force_range

        j_infos.append(j_info)

    # Applying scale if necessary.
    # Note that the mass matrix of a poly-articulated robot does not scale trivially as it is a copnfiguration-depends
    # mixing of s ** 3 factor for masses and s ** 5 factor for inertia tensors. As a result, it is much simpler to
    # consider invweight indefined, which will trigger recomputation at build time.
    if abs(1.0 - scale) > np.finfo(np.double).eps:
        l_info["pos"] *= scale
        l_info["inertial_pos"] *= scale
        l_info["inertial_mass"] *= scale**3
        l_info["inertial_i"] *= scale**5
        l_info["invweight"][:] = -1.0
        for j_info in j_infos:
            j_info["pos"] *= scale
            j_info["dofs_invweight"][:] = -1.0

    return l_info, j_infos


def parse_links(mj, scale):
    l_infos = []
    j_infos = []

    for i_l in range(mj.nbody):
        l_info, j_info = parse_link(mj, i_l, scale)

        l_infos.append(l_info)
        j_infos.append(j_info)

    return l_infos, j_infos


def parse_geom(
    mj: mujoco.MjModel, i_g: int, scale: float, surface: "gs.surfaces.Surface", xml_path: str
) -> list[dict[str, Any]]:
    mj_geom = mj.geom(i_g)

    geom_size = mj_geom.size
    is_col = mj_geom.contype or mj_geom.conaffinity
    metadata = {}

    # Store geom name in metadata
    name_start = mj.name_geomadr[i_g]
    metadata["name"] = mj.names[name_start : mj.names.find(b"\x00", name_start)].decode("utf-8")

    mj_mat_id = int(mj_geom.matid[0])
    is_2d_texture = False
    has_explicit_texcoords = False
    if mj_mat_id >= 0:
        mj_mat = mj.mat(mj_mat_id)
        tex_id_RGB = mj_mat.texid[mujoco.mjtTextureRole.mjTEXROLE_RGB]
        tex_id_RGBA = mj_mat.texid[mujoco.mjtTextureRole.mjTEXROLE_RGBA]
        tex_id = tex_id_RGB if tex_id_RGB >= 0 else tex_id_RGBA
        if tex_id >= 0:
            mj_tex = mj.tex(tex_id)
            is_2d_texture = mj_tex.type[0] == mujoco.mjtTexture.mjTEXTURE_2D
            H, W, C = mj_tex.height[0], mj_tex.width[0], mj_tex.nchannel[0]
            mj_mat_img = mj.tex_data[mj_tex.adr[0] : (mj_tex.adr[0] + H * W * C)].reshape(H, W, C)
            mj_mat_img = Image.fromarray(mj_mat_img)
        else:
            mj_mat_img = None
        is_geom_colored = not np.allclose(mj_geom.rgba, DEFAULT_GEOM_RGBA)
        mj_rgba = np.asarray(mj_geom.rgba if is_geom_colored else mj_mat.rgba, dtype=np.float32)
        mj_specular = np.full(3, mj_mat.specular[0], dtype=np.float32)
        mj_glossiness = mj_mat.shininess[0] * 128.0
        tmesh_mat = trimesh.visual.material.SimpleMaterial(
            image=mj_mat_img,
            diffuse=mj_rgba,
            specular=mj_specular,
            glossiness=mj_glossiness,
        )
    else:
        mj_rgba = np.asarray(mj_geom.rgba, dtype=np.float32)
        mj_mat = None
        tmesh_mat = trimesh.visual.material.SimpleMaterial(diffuse=mj_rgba)

    match mj_geom.type:
        case mujoco.mjtGeom.mjGEOM_PLANE:
            length, width, _ = geom_size
            length = length or 1e3
            width = width or 1e3

            uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
            mesh_params = dict(
                vertices=np.array(
                    [[-length, width, 0.0], [length, width, 0.0], [-length, -width, 0.0], [length, -width, 0.0]],
                    dtype=np.float32,
                ),
                faces=np.array([[0, 2, 3], [0, 3, 1]], dtype=np.int64),
                face_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            )
            geom_data = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            gs_type = gs.GEOM_TYPE.PLANE

        case mujoco.mjtGeom.mjGEOM_SPHERE:
            radius = geom_size[0]
            if is_col:
                tmesh = trimesh.creation.icosphere(radius=radius, subdivisions=2)
            else:
                tmesh = trimesh.creation.icosphere(radius=radius)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = None
            gs_type = gs.GEOM_TYPE.SPHERE
            geom_data = np.array([radius * scale])

        case mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            tmesh = mu.create_ellipsoid(radii=geom_size, subdivisions=2 if is_col else 3, color=None)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = None
            gs_type = gs.GEOM_TYPE.ELLIPSOID
            geom_data = geom_size * scale

        case mujoco.mjtGeom.mjGEOM_CAPSULE:
            radius = geom_size[0]
            height = geom_size[1] * 2
            count = mu.COLLISION_CAPSULE_COUNT if is_col else None
            tmesh = mu.create_capsule(radius=radius, height=height, count=count, color=None)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = None
            gs_type = gs.GEOM_TYPE.CAPSULE
            geom_data = np.array([radius * scale, height * scale])

        case mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius = geom_size[0]
            height = geom_size[1] * 2
            tmesh = trimesh.creation.cylinder(radius=radius, height=height)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = None
            gs_type = gs.GEOM_TYPE.CYLINDER
            geom_data = np.array([radius * scale, height * scale])

        case mujoco.mjtGeom.mjGEOM_BOX:
            tmesh = trimesh.creation.box(extents=geom_size * 2)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = tmesh.vertices[:, :2].copy()
            uv -= uv.min(axis=0)
            uv /= uv.max(axis=0)
            gs_type = gs.GEOM_TYPE.BOX
            geom_data = 2 * geom_size * scale

        case mujoco.mjtGeom.mjGEOM_MESH:
            mj_mesh = mj.mesh(mj_geom.dataid[0])

            vert_start = mj_mesh.vertadr[0]
            vert_end = vert_start + mj_mesh.vertnum[0]

            norm_start = int(mj.mesh_normaladr[mj_mesh.id])
            norm_end = norm_start + int(mj.mesh_normalnum[mj_mesh.id])

            face_start = mj_mesh.faceadr[0]
            face_end = face_start + mj_mesh.facenum[0]

            vertices = mj.mesh_vert[vert_start:vert_end]
            normals = mj.mesh_normal[norm_start:norm_end]
            faces = mj.mesh_face[face_start:face_end]
            norm_faces = mj.mesh_facenormal[face_start:face_end]

            tex_vert_start = int(mj.mesh_texcoordadr[mj_mesh.id])
            tex_vert_end = tex_vert_start + int(mj.mesh_texcoordnum[mj_mesh.id])

            # MuJoCo stores vertices, normals and texcoords in independently-addressed blocks, with each face
            # carrying separate vertex/normal/texcoord index triplets. Split shared vertices so that every unique
            # (vertex, normal[, texcoord]) combination becomes a single trimesh vertex.
            index_faces = [faces.ravel(), norm_faces.ravel()]
            if tex_vert_start != -1:  # -1 means no texcoord
                tex_faces = mj.mesh_facetexcoord[face_start:face_end]
                # This slice is a view of MuJoCo-owned data; transformations create new arrays
                uv = mj.mesh_texcoord[tex_vert_start:tex_vert_end]
                has_explicit_texcoords = True
                index_faces.append(tex_faces.ravel())
            else:
                uv = None

            pairs = np.stack(index_faces, axis=1)  # (face_num * 3, 2 or 3)
            uniq, _, inv, _ = unique_rows(pairs)

            vertices = vertices[uniq[:, 0]]
            normals = normals[uniq[:, 1]]
            if uv is not None:
                uv = uv[uniq[:, 2]]
                uv[:, 1] = 1.0 - uv[:, 1]
            faces = inv.reshape(-1, 3).astype(np.int64)

            mesh_params = dict(vertices=vertices, faces=faces, vertex_normals=normals)
            gs_type = gs.GEOM_TYPE.MESH
            geom_data = None

            mesh_path_start = mj.mesh_pathadr[mj_mesh.id]
            if mesh_path_start >= 0:
                # MuJoCo mixes separators in the paths it stores on Windows, so the path is normalized to name the file as
                # every other asset does.
                mesh_path, *_ = mj.paths[mesh_path_start:].decode("utf-8").split("\x00")
                metadata["mesh_path"] = os.path.normpath(mesh_path)
            # MuJoCo moves the vertices of a mesh into a frame of its own as it compiles them, which the scale of the morph
            # then scales. A mesh stated in an MJCF given as text has no file.
            asset_file = metadata.get("mesh_path", xml_path)
            if os.path.isfile(asset_file):
                metadata["asset"] = mu.MjcfAsset(
                    asset_file,
                    mj_mesh.name,
                    scale=tuple((mj.mesh_scale[mj_mesh.id] * scale).tolist()),
                    pos=tuple((mj.mesh_pos[mj_mesh.id] * scale).tolist()),
                    quat=tuple(mj.mesh_quat[mj_mesh.id].tolist()),
                )
        case _:
            gs.logger.warning(f"Unsupported MJCF geom type '{mj_geom.type}'.")
            return []

    if mj_mat is not None:
        if is_2d_texture and not has_explicit_texcoords:
            render_size = geom_size[:2].copy()
            if gs_type in (gs.GEOM_TYPE.SPHERE, gs.GEOM_TYPE.CAPSULE, gs.GEOM_TYPE.CYLINDER):
                render_size[1] = render_size[0]
            is_size_finite = render_size > 0

            object_xy = mesh_params["vertices"][:, :2].copy()
            if gs_type != gs.GEOM_TYPE.MESH:
                # Normalize finite primitive axes; true meshes and infinite plane axes remain spatial
                np.divide(object_xy, render_size, out=object_xy, where=is_size_finite)

            repeat = mj_mat.texrepeat.copy()
            if mj_geom.dataid[0] >= 0:
                # MuJoCo divides by geom size for every retained mesh dataid, including mesh-fitted primitives
                np.divide(repeat, render_size, out=repeat, where=is_size_finite)
            if mj_mat.texuniform[0]:
                # Spatial repetition includes the scale applied by the Genesis morph
                repeat *= np.where(is_size_finite, render_size, 1.0) * scale

            # MuJoCo's object-linear two-dimensional texture mapping
            #   s =  0.5 * repeat_x * x - 0.5
            #   t = -0.5 * repeat_y * y - 0.5
            uv = np.empty_like(object_xy)
            uv[:, 0] = 0.5 * repeat[0] * object_xy[:, 0] - 0.5
            uv[:, 1] = -0.5 * repeat[1] * object_xy[:, 1] - 0.5

            # Trimesh measures the vertical texture coordinate from the top edge
            uv[:, 1] = 1.0 - uv[:, 1]
        elif uv is not None and not is_2d_texture:
            uv = uv * mj_mat.texrepeat
    tmesh = trimesh.Trimesh(
        **mesh_params,
        visual=TextureVisuals(uv=uv, material=tmesh_mat),
        process=False,
    )
    info = {
        "type": gs_type,
        "pos": mj_geom.pos * scale,
        "quat": mj_geom.quat,
        "contype": mj_geom.contype[0],
        "conaffinity": mj_geom.conaffinity[0],
        "group": mj_geom.group[0],
        "data": geom_data,
        "friction": mj_geom.friction[0],
        # The coefficients apply or not depending on the condim of the contact, which the other geom may raise
        "condim": int(mj_geom.condim[0]),
        "friction_torsional": mj_geom.friction[1],
        "friction_rolling": mj_geom.friction[2],
        "sol_params": np.concatenate((mj_geom.solref, mj_geom.solimp)),
        "priority": int(mj_geom.priority[0]),
    }
    if mujoco.mj_version() < MJ_VERSION_CONTACT_MIXING:
        # A positive minimum gives two null weights the plain average
        info["solmix"] = max(mj_geom.solmix[0], mujoco.mjMINVAL)
    # A URDF states neither the density nor the mass of its geoms. A stated mass prevails over the density.
    if mj.nuser_geom:
        density, mass = mj_geom.user
        if np.isnan(mass):
            info["density"] = density
        else:
            info["mass"] = mass * scale**3
    g_infos = []
    if is_col:
        mesh = gs.Mesh.from_trimesh(tmesh, scale=scale, surface=gs.surfaces.Collision(), metadata=metadata.copy())
        g_infos.append({**info, "mesh": mesh})

    # Geometries of visual groups (0, 1 or 2) are rendered in accordance with MuJoCo, collision ones included
    if not is_col or info["group"] in (0, 1, 2):
        if mj_mat is not None and isinstance(surface, gs.surfaces.BSDF):
            # The surface the user gives prevails. MuJoCo marks a parameter the material leaves out by a negative value.
            surface = surface.model_copy()
            metallic, roughness = mj.mat_metallic[mj_mat.id], mj.mat_roughness[mj_mat.id]
            if surface.metallic_texture is None and metallic >= 0.0:
                surface.metallic_texture = gs.textures.ColorTexture(color=(metallic,))
            if surface.roughness_texture is None and roughness >= 0.0:
                surface.roughness_texture = gs.textures.ColorTexture(color=(roughness,))
            # A material emits its own color, texture included, so a color given by the user leaves no emission to apply
            emission = np.clip(mj.mat_emission[mj_mat.id] * mj_rgba[:3], 0.0, 1.0)
            if surface.emissive_texture is None and surface.diffuse_texture is None and emission.any():
                if mj_mat_img is None:
                    surface.emissive_texture = gs.textures.ColorTexture(color=emission)
                else:
                    surface.emissive_texture = gs.textures.ImageTexture(
                        image_array=np.asarray(mj_mat_img), image_color=emission
                    )
        vmesh = gs.Mesh.from_trimesh(tmesh, scale=scale, surface=surface, metadata=metadata)
        g_infos.append({**info, "vmesh": vmesh, "contype": 0, "conaffinity": 0})

    return g_infos


def parse_geoms(mj, scale, surface, xml_path):
    links_g_info = [[] for _ in range(mj.nbody)]

    # Loop over all geometries sequentially
    for i_g in range(mj.ngeom):
        if mj.geom_bodyid[i_g] < 0:
            continue

        # Parse a given geometry as its collision and visual geometries
        g_infos = parse_geom(mj, i_g, scale, surface, xml_path)

        # Assign geoms to link
        link_idx = mj.geom_bodyid[i_g]
        links_g_info[link_idx] += g_infos

    return links_g_info


def parse_equalities(mj, scale):
    eqs_info = []
    for i_eq in range(mj.neq):
        mj_equality = mj.equality(i_eq)
        if not mj.eq_active0[i_eq]:
            gs.logger.info(f"(MJCF) Equality '{mj_equality.name}' ignored since the model states it inactive.")
            continue

        eq_info = dict()
        eq_info["name"] = mj_equality.name
        eq_info["data"] = mj.eq_data[i_eq, :EQUALITY_DATA_SIZE].copy()
        eq_info["sol_params"] = np.concatenate((mj.eq_solref[i_eq], mj.eq_solimp[i_eq]))

        objs_idx = [mj.eq_obj1id[i_eq], mj.eq_obj2id[i_eq]]
        if mj.eq_objtype[i_eq] == mujoco.mjtObj.mjOBJ_SITE:
            # Must convert site into relative link position because Genesis does not implement site abstraction
            name_objadr = mj.name_bodyadr
            sites_pos, sites_quat = [], []
            for i, site_idx in enumerate(objs_idx):
                objs_idx[i] = mj.site_bodyid[site_idx]
                sites_pos.append(mj.site_pos[site_idx])
                sites_quat.append(mj.site_quat[site_idx])
            if mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_WELD:
                eq_info["data"][:3], eq_info["data"][3:6] = (sites_pos[1], sites_pos[0])
                eq_info["data"][6:10] = gu.transform_quat_by_quat(gu.inv_quat(sites_quat[1]), sites_quat[0])
            else:
                eq_info["data"][:3], eq_info["data"][3:6] = (sites_pos[0], sites_pos[1])
        elif mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_JOINT:
            name_objadr = mj.name_jntadr
        elif mj.eq_objtype[i_eq] == mujoco.mjtObj.mjOBJ_BODY:
            name_objadr = mj.name_bodyadr
        else:
            gs.raise_exception(f"Unsupported MJCF equality object type: {mj.eq_objtype[i_eq]}")

        if mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_CONNECT:
            eq_info["type"] = gs.EQUALITY_TYPE.CONNECT
            eq_info["data"][:6] *= scale
        elif mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_WELD:
            eq_info["type"] = gs.EQUALITY_TYPE.WELD
            eq_info["data"][:6] *= scale
        elif mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_JOINT:
            eq_info["type"] = gs.EQUALITY_TYPE.JOINT
            follower_scale = scale if mj.jnt_type[objs_idx[0]] == mujoco.mjtJoint.mjJNT_SLIDE else 1.0
            driver_scale = (
                scale if objs_idx[1] >= 0 and mj.jnt_type[objs_idx[1]] == mujoco.mjtJoint.mjJNT_SLIDE else 1.0
            )

            # eq_data[0:5] stores a0..a4 in q_follower - q_follower0 = sum(a_k * (q_driver - q_driver0)^k).
            # A model scale transforms a_k to s_f * a_k / s_d**k, where s_f and s_d are scale for prismatic
            # coordinates and 1.0 for revolute coordinates.
            eq_info["data"][:5] *= follower_scale / driver_scale ** np.arange(5)
        else:
            gs.raise_exception(f"Unsupported MJCF equality type: {mj.eq_type[i_eq]}")

        objs_name = []
        for obj_idx in objs_idx:
            if obj_idx < 0:
                obj_name = None
            else:
                name_start = name_objadr[obj_idx]
                obj_name, *_ = mj.names[name_start:].decode("utf-8").split("\x00")
            objs_name.append(obj_name)
        eq_info["objs_name"] = tuple(objs_name)

        eqs_info.append(eq_info)

    return eqs_info
