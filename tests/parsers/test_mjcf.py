import xml.etree.ElementTree as ET

import pytest

from ..conftest import lazy_imports

# Imported on first use (see pytest_sessionstart in tests/conftest.py)
with lazy_imports():
    import mujoco
    import numpy as np
    import trimesh

    import genesis as gs

    from ..utils.assertions import assert_allclose


@pytest.fixture
def mjcf():
    """An MJCF model with nothing but its simulation options, contact and limit time constants included.

    The time constants are stated since Genesis substitutes its own default where a model leaves them out.
    """
    mjcf = ET.Element("mujoco")
    ET.SubElement(mjcf, "compiler", angle="radian")
    option = ET.SubElement(mjcf, "option", timestep="0.002", integrator="Euler", cone="elliptic")
    ET.SubElement(option, "flag", energy="enable")
    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "geom", solref="0.02 1")
    ET.SubElement(default, "joint", solreflimit="0.02 1", solreffriction="0.02 1")
    ET.SubElement(default, "equality", solref="0.02 1")
    for tag in ("asset", "worldbody", "contact", "equality", "tendon", "actuator"):
        ET.SubElement(mjcf, tag)
    return mjcf


@pytest.fixture
def add_arm(mjcf):
    """Return a function adding a body that carries an off-center box without contacts on a joint."""

    def add_arm(name, joint_type="hinge", **joint_attributes):
        worldbody = mjcf.find("worldbody")
        axis = "1 0 0" if joint_type == "slide" else "0 1 0"
        body = ET.SubElement(worldbody, "body", name=f"{name}_body", pos=f"0 {len(worldbody)} 1")
        ET.SubElement(body, "joint", {"name": name, "type": joint_type, "axis": axis, **joint_attributes})
        ET.SubElement(body, "geom", type="box", size="0.1 0.05 0.02", pos="0.1 0 0", contype="0", conaffinity="0")
        return body

    return add_arm


@pytest.fixture
def check_parity(mjcf, show_viewer):
    """Return a function simulating the model in both engines and comparing the generalized positions.

    The control of an actuator with a position or velocity feedback is a position target in Genesis, and the one of an
    actuator without any is the joint force that its gain and its gear give. The baseline is the same model without the
    features under test. Each of its kinematic trees must move differently in MuJoCo, otherwise the comparison would
    hold whether or not Genesis reads the feature of that tree.
    """

    def check_parity(
        *,
        baseline=None,
        gravity="0 0 -9.81",
        qvel=0.0,
        ctrl=0.0,
        enable_mujoco_compatibility=True,
        tol=1e-6,
    ):
        qpos_mj = []
        for model_mjcf in (baseline, mjcf):
            if model_mjcf is None:
                continue
            model_mjcf.find("option").set("gravity", gravity)
            mj_model = mujoco.MjModel.from_xml_string(ET.tostring(model_mjcf, encoding="unicode"))
            mj_data = mujoco.MjData(mj_model)
            mj_data.qvel[:] = qvel
            if mj_model.nu:
                mj_data.ctrl[:] = ctrl
            for _ in range(100):
                mujoco.mj_step(mj_model, mj_data)
            mujoco.mj_forward(mj_model, mj_data)
            qpos_mj.append(mj_data.qpos.copy())
        if baseline is not None:
            joints_delta = np.maximum.reduceat(np.abs(qpos_mj[1] - qpos_mj[0]), mj_model.jnt_qposadr)
            joints_root_idx = mj_model.body_rootid[mj_model.jnt_bodyid]
            for i_root in np.unique(joints_root_idx):
                is_moved = joints_delta[joints_root_idx == i_root].max() > 20.0 * tol
                assert is_moved, f"The baseline of '{mj_model.body(i_root).name}' moves alike."

        is_implicit = mj_model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=mj_model.opt.timestep,
                gravity=mj_model.opt.gravity,
            ),
            rigid_options=gs.options.RigidOptions(
                integrator=gs.integrator.implicitfast if is_implicit else gs.integrator.Euler,
                iterations=100,
                tolerance=1e-10,
                friction_cone=gs.friction_cone.elliptic,
                enable_torsional_friction=True,
                enable_rolling_friction=True,
                constraint_timeconst=None,
                enable_mujoco_compatibility=enable_mujoco_compatibility,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(8.0, -4.0, 5.0),
                camera_lookat=(0.0, 6.0, 0.5),
            ),
            show_viewer=show_viewer,
        )
        entity = scene.add_entity(
            gs.morphs.MJCF(
                file=ET.tostring(mjcf, encoding="unicode"),
                default_armature=0.0,
                align=False,
            )
        )
        scene.build()
        entity.set_dofs_velocity(qvel)
        for i_a in range(mj_model.nu):
            joints_idx = mj_model.actuator_trnid[i_a, 0]
            if mj_model.actuator_trntype[i_a] == mujoco.mjtTrn.mjTRN_TENDON:
                wraps_start = mj_model.tendon_adr[joints_idx]
                joints_idx = mj_model.wrap_objid[wraps_start : wraps_start + mj_model.tendon_num[joints_idx]]
            dofs_idx = np.atleast_1d(mj_model.jnt_dofadr[joints_idx])
            if mj_model.actuator_biastype[i_a] == mujoco.mjtBias.mjBIAS_NONE:
                gain = mj_model.actuator_gear[i_a, 0] * mj_model.actuator_gainprm[i_a, 0]
                entity.control_dofs_force(gain * mj_data.ctrl[i_a], dofs_idx)
            else:
                entity.control_dofs_position(mj_data.ctrl[i_a], dofs_idx)
        for _ in range(100):
            scene.step()
        assert_allclose(entity.get_qpos(), mj_data.qpos, tol=tol)
        return scene, entity, mj_data

    return check_parity


def test_joint_attributes(mjcf, add_arm, check_parity, tol):
    joints, qvel = [], []
    for i, (joint_type, attributes) in enumerate(
        (
            ("hinge", dict(damping="0.05")),
            ("hinge", dict(armature="0.05")),
            ("hinge", dict(frictionloss="0.2")),
            ("hinge", dict(stiffness="5")),
            ("hinge", dict(stiffness="5", springref="0.4")),
            ("hinge", dict(stiffness="5", ref="0.3")),
            ("hinge", dict(springdamper="0.1 1")),
            ("hinge", dict(range="-1 0.1")),
            ("hinge", dict(range="-1 0.1", margin="0.05")),
            ("hinge", dict(range="-1 0.1", solreflimit="0.1 1")),
            ("hinge", dict(range="-1 0.1", solimplimit="0.1 0.2 0.1")),
            ("slide", dict(stiffness="50")),
            ("slide", dict(stiffness="50", springref="0.1")),
            ("slide", dict(range="-0.1 0.1")),
            ("free", dict(damping="0.5")),
            ("free", dict(armature="0.1")),
            ("ball", dict(damping="0.05")),
            ("ball", dict(armature="0.05")),
            ("ball", dict(stiffness="1")),
        )
    ):
        # The attributes after the first one refine it, so the baseline keeps the first one
        name, *refinements = attributes
        joint = add_arm(f"joint_{i}", joint_type, **({name: attributes[name]} if refinements else {})).find("joint")
        joints.append((joint, attributes))
        qvel.append(np.linspace(1.0, 2.0, {"free": 6, "ball": 3}.get(joint_type, 1)))
    # A spring on each of two joints of a same link
    shared_link = add_arm("shared")
    ET.SubElement(shared_link, "joint", type="hinge", axis="0 0 1", stiffness="2", springref="0.2")
    joints.append((shared_link.find("joint"), dict(stiffness="5")))
    qvel.append(np.zeros((2,)))
    baseline = ET.fromstring(ET.tostring(mjcf))
    for joint, attributes in joints:
        joint.attrib.update(attributes)

    _, entity, mj_data = check_parity(
        baseline=baseline,
        gravity="4 0 -9",
        qvel=np.concatenate(qvel),
    )
    # The links are one step behind the generalized positions in compatibility mode, unless these are set
    entity.set_qpos(mj_data.qpos)
    assert_allclose(entity.get_potential_energy(), mj_data.energy[0], tol=tol)


@pytest.mark.parametrize(
    "integrator, enable_mujoco_compatibility, tol",
    [
        ("Euler", True, 1e-6),
        ("implicitfast", True, 1e-6),
        # The engines integrate a free body differently then, so they agree up to the truncation error of the timestep
        ("implicitfast", False, 2e-3),
    ],
)
def test_body_gravcomp(integrator, enable_mujoco_compatibility, tol, mjcf, add_arm, check_parity):
    mjcf.find("option").set("integrator", integrator)
    arm = add_arm("joint")
    # The center of mass of the free body lies away from those of its two links
    free = ET.SubElement(mjcf.find("worldbody"), "body", pos="0 1 1")
    ET.SubElement(free, "freejoint")
    ET.SubElement(free, "geom", type="box", size="0.1 0.05 0.02", mass="3", contype="0", conaffinity="0")
    free_child = ET.SubElement(free, "body", pos="0.2 0.1 0.05")
    ET.SubElement(free_child, "geom", type="box", size="0.05 0.05 0.05", mass="2", contype="0", conaffinity="0")
    baseline = ET.fromstring(ET.tostring(mjcf))
    arm.set("gravcomp", "0.5")
    free.set("gravcomp", "1")
    free_child.set("gravcomp", "0.7")
    check_parity(
        baseline=baseline,
        enable_mujoco_compatibility=enable_mujoco_compatibility,
        tol=tol,
    )


def test_actuator_attributes(mjcf, add_arm, check_parity, tol):
    actuators = (
        ("motor", dict(ctrlrange="-0.1 0.1"), 0.2),
        ("motor", dict(ctrlrange="-0.1 0.1", gear="3"), 0.2),
        ("motor", dict(forcerange="-0.1 0.1"), 0.2),
        ("motor", dict(forcerange="-0.05 0.05", gear="10"), 0.2),
        ("motor", dict(armature="0.05"), 0.2),
        ("motor", dict(damping="0.5"), 0.2),
        ("general", dict(gainprm="10", ctrlrange="-0.05 0.05"), 0.2),
        ("general", dict(gainprm="5", biastype="affine", biasprm="0.5 -3 -0.2"), 0.5),
        ("velocity", dict(kv="1"), 0.5),
        ("velocity", dict(kv="1", gear="3"), 0.5),
        ("position", dict(kp="5", kv="0.2"), 0.5),
        ("position", dict(kp="5", dampratio="1"), 0.5),
        ("position", dict(kp="5", kv="0.2", gear="3"), 0.5),
        ("position", dict(kp="5", kv="0.2", forcerange="-1 1"), 0.5),
        ("position", dict(kp="5", kv="0.2", gear="-2", ctrlrange="-0.1 0.1"), 0.5),
        ("position", dict(kp="5", ctrlrange="-0.1 0.2"), 0.5),
    )
    tendons_coef = (("1",), ("-1",), ("0.5", "0.5"))
    for i in range(len(actuators)):
        add_arm(f"joint_{i}")
    add_arm("in_parent")
    add_arm("position_and_velocity")
    for i, coefs in enumerate(tendons_coef):
        tendon = ET.SubElement(mjcf.find("tendon"), "fixed", name=f"tendon_{i}")
        for j, coef in enumerate(coefs):
            add_arm(f"tendon_{i}_joint_{j}")
            ET.SubElement(tendon, "joint", joint=f"tendon_{i}_joint_{j}", coef=coef)
    baseline = ET.fromstring(ET.tostring(mjcf))

    actuator = mjcf.find("actuator")
    for i, (actuator_type, attributes, _) in enumerate(actuators):
        ET.SubElement(actuator, actuator_type, attributes, joint=f"joint_{i}")
    ET.SubElement(actuator, "position", jointinparent="in_parent", kp="5", kv="0.2")
    ET.SubElement(actuator, "position", joint="position_and_velocity", kp="5")
    ET.SubElement(actuator, "velocity", joint="position_and_velocity", kv="0.2")
    for i in range(len(tendons_coef)):
        ET.SubElement(actuator, "position", tendon=f"tendon_{i}", kp="5", kv="0.2", forcerange="-2 1")
    scene, entity, _ = check_parity(
        baseline=baseline,
        ctrl=np.array([*(ctrl for *_, ctrl in actuators), 0.5, 0.0, 0.0, *(0.5 for _ in tendons_coef)]),
    )

    # A gain set by the user takes targets in joint units, which the range of the actuator does not bound
    dof_idx = len(actuators) - 1
    entity.set_dofs_kp(8.0, dof_idx)
    scene.step()
    # The position is the one the step started from in compatibility mode
    dof_pos = entity.get_dofs_position(dof_idx)
    assert_allclose(entity.get_dofs_control_force(dof_idx), 8.0 * (0.5 - dof_pos), tol=tol)


@pytest.mark.parametrize("has_world_geom", [False, True])
def test_equality(has_world_geom, mjcf, add_arm, check_parity):
    worldbody = mjcf.find("worldbody")
    if has_world_geom:
        ET.SubElement(worldbody, "geom", type="box", size="0.1 0.1 0.1", pos="0 0 -5", contype="0", conaffinity="0")
    equalities, qvel = [], []
    for i, attributes in enumerate(
        (
            dict(polycoef="0 1 0 0 0"),
            dict(polycoef="0.1 0.5 0.2 0 0"),
            dict(active="false"),
        )
    ):
        add_arm(f"left_{i}")
        add_arm(f"right_{i}")
        equalities.append(("joint", dict(joint1=f"left_{i}", joint2=f"right_{i}", **attributes)))
        qvel += [1.0, 0.0]
    add_arm("locked")
    equalities.append(("joint", dict(joint1="locked")))
    qvel.append(1.0)
    for i, (equality_type, attributes) in enumerate(
        (
            ("weld", dict()),
            ("weld", dict(anchor="0.1 0 0", torquescale="0.01")),
            ("weld", dict(active="false")),
            ("connect", dict(anchor="0.1 0 0")),
            ("connect", dict(anchor="0.1 0 0", active="false")),
        )
    ):
        add_arm(f"box_{i}", "free")
        equalities.append((equality_type, dict(body1=f"box_{i}_body", **attributes)))
        qvel += [0.0] * 6
    # Sites of the world, then of two bodies without a name
    y = len(worldbody)
    ET.SubElement(worldbody, "site", name="world_corner", pos=f"0.1 {y} 1")
    for name, x in (("corner", 0.0), ("left_site", 1.0), ("right_site", 2.0)):
        body = ET.SubElement(worldbody, "body", pos=f"{x} {y} 1")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="box", size="0.05 0.05 0.05", contype="0", conaffinity="0")
        ET.SubElement(body, "site", name=name, pos="0.1 0 0")
        qvel += [0.0] * 6
    equalities.append(("connect", dict(site1="corner", site2="world_corner")))
    equalities.append(("connect", dict(site1="left_site", site2="right_site")))

    baseline = ET.fromstring(ET.tostring(mjcf))
    for equality_type, attributes in equalities:
        ET.SubElement(mjcf.find("equality"), equality_type, attributes)
        if "active" in attributes:
            ET.SubElement(baseline.find("equality"), equality_type, {**attributes, "active": "true"})
    check_parity(
        baseline=baseline,
        qvel=np.array(qvel),
        tol=2e-5,
    )


def test_contact_attributes(mjcf, check_parity):
    worldbody = mjcf.find("worldbody")
    refinements = []
    for i, (ground_attributes, ball_attributes) in enumerate(
        (
            (dict(friction="0.05"), dict(friction="0.05")),
            (dict(solref="0.2 1"), dict()),
            (dict(solref="-500 -10"), dict()),
            (dict(solimp="0.05 0.1 0.1"), dict()),
            (dict(contype="0", conaffinity="0"), dict()),
            (dict(contype="2", conaffinity="2"), dict()),
            (dict(condim="1"), dict(condim="1")),
            (dict(condim="1", friction="0.05"), dict(friction="0.02")),
            (dict(condim="3"), dict(friction="0.05", condim="1", priority="1")),
            (dict(), dict(friction="0.05", priority="1")),
            (dict(), dict(solref="0.2 1", priority="1")),
            (dict(), dict(solref="0.2 1", solmix="19")),
        )
    ):
        ground = ET.SubElement(worldbody, "geom", type="box", size="1 0.4 0.1", pos=f"0 {i} -0.1", friction="0.3")
        body = ET.SubElement(worldbody, "body", name=f"ball_{i}", pos=f"0 {i} 0.12")
        ET.SubElement(body, "freejoint")
        ball = ET.SubElement(body, "geom", size="0.1", friction="0.3")
        # The last attribute is the one under test, the ones before it being what it acts on
        geom, attributes = (ball, ball_attributes) if ball_attributes else (ground, ground_attributes)
        *_, name = attributes
        refinements.append((geom, name, attributes[name]))
        for geom_, attributes_ in ((ground, ground_attributes), (ball, ball_attributes)):
            geom_.attrib.update({key: value for key, value in attributes_.items() if (geom_, key) != (geom, name)})
    baseline = ET.fromstring(ET.tostring(mjcf))
    for geom, name, value in refinements:
        geom.set(name, value)
    check_parity(
        baseline=baseline,
        gravity="4 0 -9",
        tol=5e-6,
    )


def test_ground_geom_types_and_exclude(mjcf, check_parity):
    worldbody = mjcf.find("worldbody")
    vertices = 2.0 * trimesh.creation.box().vertices * (1.0, 1.0, 0.1)
    ET.SubElement(mjcf.find("asset"), "mesh", name="ground", vertex=" ".join(map(str, vertices.flatten())))
    # The plane spans the ground under every ball, so it lies far below the others
    grounds = (
        (dict(type="mesh", mesh="ground"), 0.0),
        (dict(type="box", size="1 1 0.1"), 0.0),
        (dict(type="plane", size="1 1 1"), -5.0),
        (dict(type="box", size="1 1 0.1"), 0.0),
    )
    for i, (_, z) in enumerate(grounds):
        body = ET.SubElement(worldbody, "body", name=f"ball_{i}", pos=f"0 {3 * i} {z + 0.12}")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", size="0.1")
    baseline = ET.fromstring(ET.tostring(mjcf))
    for i, (attributes, z) in enumerate(grounds):
        z_offset = 0.0 if attributes["type"] == "plane" else -0.1
        for model_mjcf in (mjcf, baseline) if i == len(grounds) - 1 else (mjcf,):
            ET.SubElement(model_mjcf.find("worldbody"), "geom", attributes, pos=f"0 {3 * i} {z + z_offset}")
    ET.SubElement(mjcf.find("contact"), "exclude", body1="world", body2=f"ball_{len(grounds) - 1}")
    check_parity(
        baseline=baseline,
        tol=2e-6,
    )


def test_macro_elements(mjcf, check_parity):
    worldbody = mjcf.find("worldbody")
    cable = ET.SubElement(
        worldbody, "composite", type="cable", curve="s 0 0", count="6 1 1", size="0.5", initial="none"
    )
    ET.SubElement(cable, "joint", kind="main", damping="0.01")
    ET.SubElement(cable, "geom", type="capsule", size="0.01", contype="0", conaffinity="0")
    replicate = ET.SubElement(worldbody, "replicate", count="3", offset="0 0.5 0")
    frame = ET.SubElement(replicate, "frame", pos="0 1 1", euler="0 0.5 0")
    body = ET.SubElement(frame, "body")
    ET.SubElement(body, "joint", axis="0 1 0")
    ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.02", contype="0", conaffinity="0")
    check_parity()


def test_geom_mass(mjcf, tol):
    masses = []
    for i, (attributes, mass) in enumerate(
        (
            (dict(), 8.0),
            (dict(density="300"), 2.4),
            (dict(mass="3"), 3.0),
            (dict(mass="3", contype="0", conaffinity="0"), 3.0),
        )
    ):
        body = ET.SubElement(mjcf.find("worldbody"), "body", pos=f"0 {i} 0")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="box", size="0.1 0.1 0.1", **attributes)
        masses.append(mass)

    scene = gs.Scene()
    entities = [
        scene.add_entity(
            gs.morphs.MJCF(
                file=ET.tostring(mjcf, encoding="unicode"),
                recompute_inertia=recompute_inertia,
            )
        )
        for recompute_inertia in (False, True)
    ]
    scene.build()
    for entity in entities:
        assert_allclose([link.get_mass() for link in entity.links if link.n_dofs], masses, tol=tol)


def test_attached_model(tmp_path):
    (tmp_path / "parts").mkdir()
    part = ET.Element("mujoco")
    part_body = ET.SubElement(ET.SubElement(part, "worldbody"), "body", name="part")
    ET.SubElement(part_body, "joint", name="part_joint")
    ET.SubElement(part_body, "geom", size="0.1")
    ET.ElementTree(part).write(tmp_path / "parts" / "part.xml")

    main = ET.Element("mujoco")
    ET.SubElement(ET.SubElement(main, "asset"), "model", name="part", file="parts/part.xml")
    body = ET.SubElement(ET.SubElement(main, "worldbody"), "body", name="main")
    ET.SubElement(body, "joint", name="main_joint")
    ET.SubElement(body, "geom", type="box", size="0.1 0.1 0.1")
    ET.SubElement(body, "attach", model="part", body="part", prefix="attached_")
    ET.ElementTree(main).write(tmp_path / "main.xml")

    scene = gs.Scene()
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=str(tmp_path / "main.xml"),
        )
    )
    scene.build()
    assert [joint.name for joint in entity.joints if joint.n_dofs] == ["main_joint", "attached_part_joint"]
    assert len(entity.geoms) == 2


def test_material_attributes(mjcf):
    colors = []
    for i, (material_attributes, geom_attributes, texture_name, color) in enumerate(
        (
            (None, dict(rgba="1 0 0 1"), "diffuse_texture", (1.0, 0.0, 0.0)),
            (dict(rgba="1 0 0 1"), dict(), "diffuse_texture", (1.0, 0.0, 0.0)),
            (dict(rgba="1 0 0 1"), dict(rgba="0 0 1 1"), "diffuse_texture", (0.0, 0.0, 1.0)),
            (dict(rgba="1 0 0 0.4"), dict(), "opacity_texture", (0.4,)),
            (dict(metallic="0.8"), dict(), "metallic_texture", (0.8,)),
            (dict(roughness="0.2"), dict(), "roughness_texture", (0.2,)),
            (dict(emission="0.6"), dict(), "emissive_texture", (0.6, 0.6, 0.6)),
        )
    ):
        body = ET.SubElement(mjcf.find("worldbody"), "body", pos=f"0 {i} 0")
        ET.SubElement(body, "joint")
        geom = ET.SubElement(body, "geom", size="0.1", **geom_attributes)
        if material_attributes is not None:
            ET.SubElement(mjcf.find("asset"), "material", name=f"material_{i}", **material_attributes)
            geom.set("material", f"material_{i}")
        colors.append((texture_name, color))

    scene = gs.Scene()
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(mjcf, encoding="unicode"),
        )
    )
    scene.build()
    for vgeom, (texture_name, color) in zip(entity.vgeoms, colors, strict=True):
        surface = vgeom.vmesh.surface
        texture = {
            "diffuse_texture": surface.diffuse_texture,
            "opacity_texture": surface.opacity_texture,
            "metallic_texture": surface.metallic_texture,
            "roughness_texture": surface.roughness_texture,
            "emissive_texture": surface.emissive_texture,
        }[texture_name]
        # Colors are stored on 8 bits
        assert_allclose(texture.color, color, atol=5e-3)
