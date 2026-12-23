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
    ET.SubElement(mjcf, "option", timestep="0.002", integrator="Euler", cone="elliptic")
    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "geom", solref="0.02 1")
    ET.SubElement(default, "joint", solreflimit="0.02 1", solreffriction="0.02 1")
    ET.SubElement(default, "equality", solref="0.02 1")
    for tag in ("asset", "worldbody", "contact", "equality", "tendon", "actuator"):
        ET.SubElement(mjcf, tag)
    return mjcf


@pytest.fixture
def add_arm(mjcf):
    """Add a body carrying an off-center box without contacts, on one joint of the given attributes."""

    def add_arm(name, joint_type="hinge", y=0.0, **joint_attributes):
        axis = "1 0 0" if joint_type == "slide" else "0 1 0"
        body = ET.SubElement(mjcf.find("worldbody"), "body", name=f"{name}_body", pos=f"0 {y} 1")
        ET.SubElement(body, "joint", {"name": name, "type": joint_type, "axis": axis, **joint_attributes})
        ET.SubElement(body, "geom", type="box", size="0.1 0.05 0.02", pos="0.1 0 0", contype="0", conaffinity="0")
        return body

    return add_arm


@pytest.fixture
def add_ball(mjcf):
    """Add a free sphere of radius 0.1 falling on the ground from a height of 2 centimeters."""

    def add_ball(**geom_attributes):
        body = ET.SubElement(mjcf.find("worldbody"), "body", name="ball", pos="0 0 0.12")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", {"name": "ball", "size": "0.1", **geom_attributes})
        return body

    return add_ball


@pytest.fixture
def check_parity(mjcf, show_viewer):
    """Simulate a model in both engines and compare the generalized positions.

    The control of an actuator with a position or velocity feedback is a position target in Genesis, and the one of an
    actuator without any is the joint force that its gain and its gear give. A 'baseline' is the same model without the
    feature under test: it must move MuJoCo away, otherwise the comparison would hold whether or not Genesis reads it.
    """

    def check_parity(
        *,
        baseline=None,
        gravity="0 0 -9.81",
        qpos=None,
        qvel=None,
        ctrl=None,
        enable_mujoco_compatibility=True,
        n_steps=100,
        tol=1e-6,
    ):
        qpos_mj = []
        is_implicit = mjcf.find("option").get("integrator") == "implicitfast"
        for model_mjcf in (mjcf, baseline):
            if model_mjcf is None:
                continue
            model_mjcf.find("option").set("gravity", gravity)
            mj_model = mujoco.MjModel.from_xml_string(ET.tostring(model_mjcf, encoding="unicode"))
            mj_data = mujoco.MjData(mj_model)
            if qpos is not None:
                mj_data.qpos[:] = qpos
            if qvel is not None:
                mj_data.qvel[:] = qvel
            if ctrl is not None and mj_model.nu:
                mj_data.ctrl[:] = ctrl
            for _ in range(n_steps):
                mujoco.mj_step(mj_model, mj_data)
            qpos_mj.append(mj_data.qpos.copy())
        if baseline is not None:
            assert np.abs(qpos_mj[0] - qpos_mj[1]).max() > 20.0 * tol

        mj_model = mujoco.MjModel.from_xml_string(ET.tostring(mjcf, encoding="unicode"))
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
                camera_pos=(0.5, -2.5, 1.5),
                camera_lookat=(0.0, 0.0, 0.7),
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
        if qpos is not None:
            entity.set_qpos(qpos)
        if qvel is not None:
            entity.set_dofs_velocity(qvel)
        if ctrl is not None:
            dofs_idx = range(entity.n_dofs)
            if (mj_model.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE).all():
                entity.control_dofs_force(mj_model.actuator_gear[0, 0] * mj_model.actuator_gainprm[0, 0] * ctrl)
            else:
                entity.control_dofs_position(ctrl, dofs_idx)
        for _ in range(n_steps):
            scene.step()
        assert_allclose(entity.get_qpos(), qpos_mj[0], tol=tol)

    return check_parity


@pytest.mark.parametrize(
    "joint_type, attributes",
    [
        ("hinge", dict(damping="0.05")),
        ("hinge", dict(armature="0.05")),
        ("hinge", dict(frictionloss="0.2")),
        ("hinge", dict(stiffness="5")),
        ("hinge", dict(springdamper="0.1 1")),
        ("hinge", dict(range="-1 0.1")),
        ("hinge", dict(range="-1 0.1", solreflimit="0.1 1")),
        ("hinge", dict(range="-1 0.1", solimplimit="0.1 0.2 0.1")),
        ("slide", dict(stiffness="50")),
        ("slide", dict(range="-0.1 0.1")),
        ("free", dict(damping="0.5")),
        ("free", dict(armature="0.1")),
        ("ball", dict(damping="0.05")),
        ("ball", dict(armature="0.05")),
        ("hinge", dict(stiffness="5", springref="0.4")),
        ("hinge", dict(stiffness="5", ref="0.3")),
        ("slide", dict(stiffness="50", springref="0.1")),
        ("ball", dict(stiffness="1")),
        ("hinge", dict(range="-1 0.1", margin="0.05")),
    ],
)
def test_joint_attributes(joint_type, attributes, mjcf, add_arm, check_parity):
    # The attributes after the first one refine it, so that the baseline keeps the first one
    joint = add_arm("joint", joint_type).find("joint")
    (name, value), *refinements = attributes.items()
    if refinements:
        joint.set(name, value)
    baseline = ET.fromstring(ET.tostring(mjcf))
    joint.attrib.update(attributes)

    n_dofs = {"free": 6, "ball": 3}.get(joint_type, 1)
    check_parity(
        baseline=baseline,
        gravity="4 0 -9",
        qvel=np.linspace(1.0, 2.0, n_dofs),
    )


def test_joint_spring_shared_link(mjcf, add_arm, check_parity):
    arm = add_arm("joint")
    ET.SubElement(arm, "joint", type="hinge", axis="0 0 1", stiffness="2", springref="0.2")
    baseline = ET.fromstring(ET.tostring(mjcf))
    arm.find("joint").set("stiffness", "5")
    check_parity(
        baseline=baseline,
    )


def test_joint_spring_energy(mjcf, add_arm, tol):
    add_arm("hinge", stiffness="5", springref="0.4")
    add_arm("ball", "ball", y=1.0, stiffness="2")
    ET.SubElement(mjcf.find("option"), "flag", energy="enable")

    mj_model = mujoco.MjModel.from_xml_string(ET.tostring(mjcf, encoding="unicode"))
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = [-0.3, 0.8, 0.0, 0.6, 0.0]
    mujoco.mj_forward(mj_model, mj_data)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=mj_model.opt.gravity,
        ),
    )
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(mjcf, encoding="unicode"),
        )
    )
    scene.build()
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


@pytest.mark.parametrize(
    "actuator_type, attributes, ctrl",
    [
        ("motor", dict(joint="joint", gear="3", ctrlrange="-0.1 0.1"), 0.2),
        ("motor", dict(joint="joint", ctrlrange="-0.1 0.1"), 0.2),
        ("motor", dict(joint="joint", forcerange="-0.1 0.1"), 0.2),
        ("position", dict(joint="joint", kp="5", kv="0.2"), 0.5),
        ("position", dict(joint="joint", kp="5", dampratio="1"), 0.5),
        ("position", dict(joint="joint", kp="5", kv="0.2", forcerange="-1 1"), 0.5),
        ("velocity", dict(joint="joint", kv="1"), 0.5),
        ("general", dict(joint="joint", gainprm="5", biastype="affine", biasprm="0.5 -3 -0.2"), 0.5),
        ("motor", dict(joint="joint", gear="10", forcerange="-0.05 0.05"), 0.2),
        ("general", dict(joint="joint", gainprm="10", ctrlrange="-0.05 0.05"), 0.2),
        ("position", dict(joint="joint", kp="5", kv="0.2", gear="3"), 0.5),
        ("velocity", dict(joint="joint", kv="1", gear="3"), 0.5),
        ("position", dict(joint="joint", kp="5", kv="0.2", ctrlrange="-0.1 0.1"), 0.5),
        ("position", dict(joint="joint", kp="5", kv="0.2", gear="-2", ctrlrange="-0.1 0.1"), 0.5),
        ("position", dict(jointinparent="joint", kp="5", kv="0.2"), 0.5),
        ("motor", dict(joint="joint", armature="0.05"), 0.2),
        ("motor", dict(joint="joint", damping="0.5"), 0.2),
    ],
)
def test_actuator_attributes(actuator_type, attributes, ctrl, mjcf, add_arm, check_parity):
    add_arm("joint")
    baseline = ET.fromstring(ET.tostring(mjcf))
    ET.SubElement(mjcf.find("actuator"), actuator_type, attributes)
    check_parity(
        baseline=baseline,
        ctrl=np.array([ctrl]),
    )


def test_actuator_position_and_velocity(mjcf, add_arm, check_parity):
    add_arm("joint")
    baseline = ET.fromstring(ET.tostring(mjcf))
    ET.SubElement(mjcf.find("actuator"), "position", joint="joint", kp="5")
    ET.SubElement(mjcf.find("actuator"), "velocity", joint="joint", kv="0.2")
    check_parity(
        baseline=baseline,
        ctrl=np.array([0.0]),
    )


def test_actuator_ctrlrange_and_set_dofs_kp(mjcf, add_arm, show_viewer, tol):
    add_arm("joint")
    ET.SubElement(mjcf.find("actuator"), "position", joint="joint", kp="5", ctrlrange="-0.1 0.2")

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, -2.5, 1.5),
            camera_lookat=(0.0, 0.0, 0.7),
        ),
        show_viewer=show_viewer,
    )
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(mjcf, encoding="unicode"),
        )
    )
    scene.build()
    entity.control_dofs_position(0.5)
    scene.step()
    assert_allclose(entity.get_dofs_control_force(), 5.0 * 0.2, tol=tol)

    # A gain set by the user takes targets in joint units, which the range of the actuator does not bound
    entity.set_dofs_kp(8.0)
    dofs_pos = entity.get_dofs_position()
    scene.step()
    assert_allclose(entity.get_dofs_control_force(), 8.0 * (0.5 - dofs_pos), tol=tol)


@pytest.mark.parametrize("coefs", [("1",), ("-1",), ("0.5", "0.5")])
def test_fixed_tendon(coefs, mjcf, add_arm, check_parity):
    tendon = ET.SubElement(mjcf.find("tendon"), "fixed", name="tendon")
    for i, coef in enumerate(coefs):
        add_arm(f"joint_{i}", y=float(i))
        ET.SubElement(tendon, "joint", joint=f"joint_{i}", coef=coef)
    baseline = ET.fromstring(ET.tostring(mjcf))
    ET.SubElement(mjcf.find("actuator"), "position", tendon="tendon", kp="5", kv="0.2", forcerange="-2 1")
    check_parity(
        baseline=baseline,
        ctrl=np.array([0.5]),
    )


@pytest.mark.parametrize(
    "equality_type, attributes, has_world_geom",
    [
        ("joint", dict(joint1="left", joint2="right", polycoef="0 1 0 0 0"), True),
        ("joint", dict(joint1="left", joint2="right", polycoef="0.1 0.5 0.2 0 0"), True),
        ("joint", dict(joint1="left"), True),
        ("weld", dict(body1="box"), True),
        ("weld", dict(body1="box", anchor="0.1 0 0", torquescale="0.01"), True),
        ("connect", dict(body1="box", anchor="0.1 0 0"), True),
        ("connect", dict(site1="corner", site2="world_corner"), True),
        ("weld", dict(body1="box"), False),
        ("connect", dict(body1="box", anchor="0.1 0 0"), False),
        ("joint", dict(joint1="left", joint2="right", active="false"), True),
        ("weld", dict(body1="box", active="false"), True),
        ("connect", dict(body1="box", anchor="0.1 0 0", active="false"), True),
    ],
)
def test_equality(equality_type, attributes, has_world_geom, mjcf, add_arm, check_parity):
    worldbody = mjcf.find("worldbody")
    if has_world_geom:
        ET.SubElement(worldbody, "geom", type="box", size="0.1 0.1 0.1", pos="0 0 -5", contype="0", conaffinity="0")
    if equality_type == "joint":
        for name, y in (("left", 0.0), ("right", 1.0)):
            add_arm(name, y=y)
        qvel = [1.0, 0.0]
    else:
        body = ET.SubElement(worldbody, "body", name="box", pos="0 0 1")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="box", size="0.05 0.05 0.05", contype="0", conaffinity="0")
        ET.SubElement(body, "site", name="corner", pos="0.1 0 0")
        ET.SubElement(worldbody, "site", name="world_corner", pos="0.1 0 1")
        qvel = None
    baseline = ET.fromstring(ET.tostring(mjcf))
    if "active" in attributes:
        ET.SubElement(baseline.find("equality"), equality_type, {**attributes, "active": "true"})
    ET.SubElement(mjcf.find("equality"), equality_type, attributes)
    check_parity(
        baseline=baseline,
        qvel=qvel,
        tol=2e-5,
    )


def test_equality_unnamed_bodies(mjcf, check_parity):
    for name, x in (("left_site", -0.5), ("right_site", 0.5)):
        body = ET.SubElement(mjcf.find("worldbody"), "body", pos=f"{x} 0 1")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", size="0.05", contype="0", conaffinity="0")
        ET.SubElement(body, "site", name=name)
    baseline = ET.fromstring(ET.tostring(mjcf))
    ET.SubElement(mjcf.find("equality"), "connect", site1="left_site", site2="right_site")
    check_parity(
        baseline=baseline,
        tol=2e-5,
    )


@pytest.mark.parametrize(
    "ground_attributes, ball_attributes",
    [
        (dict(friction="0.05"), dict(friction="0.05")),
        (dict(solref="0.2 1"), dict()),
        (dict(solimp="0.05 0.1 0.1"), dict()),
        (dict(contype="0", conaffinity="0"), dict()),
        (dict(contype="2", conaffinity="2"), dict()),
        (dict(condim="1"), dict(condim="1")),
        (dict(condim="1", friction="0.05"), dict(friction="0.02")),
        (dict(condim="3"), dict(friction="0.05", condim="1", priority="1")),
        (dict(), dict(friction="0.05", priority="1")),
        (dict(), dict(solref="0.2 1", priority="1")),
        (dict(), dict(solref="0.2 1", solmix="19")),
        (dict(solref="-500 -10"), dict()),
    ],
)
def test_contact_attributes(ground_attributes, ball_attributes, mjcf, add_ball, check_parity):
    ground = ET.SubElement(mjcf.find("worldbody"), "geom", type="plane", size="1 1 1", friction="0.3")
    ball = add_ball(friction="0.3").find("geom")
    ground.attrib.update(ground_attributes)
    ball.attrib.update(ball_attributes)
    # The last attribute is the one under test, the ones before it being what it acts on
    geom, attributes = (ball, ball_attributes) if ball_attributes else (ground, ground_attributes)
    *_, (name, value) = attributes.items()
    geom.attrib.pop(name)
    if name == "friction":
        geom.set(name, "0.3")
    baseline = ET.fromstring(ET.tostring(mjcf))
    geom.set(name, value)
    check_parity(
        baseline=baseline,
        gravity="4 0 -9",
        tol=5e-6,
    )


def test_contact_exclude(mjcf, add_ball, check_parity):
    ET.SubElement(mjcf.find("worldbody"), "geom", name="ground", type="plane", size="1 1 1")
    add_ball()
    baseline = ET.fromstring(ET.tostring(mjcf))
    ET.SubElement(mjcf.find("contact"), "exclude", body1="world", body2="ball")
    check_parity(
        baseline=baseline,
    )


@pytest.mark.parametrize("ground_type", ["plane", "box", "mesh"])
def test_ground_geom_types(ground_type, mjcf, add_ball, check_parity):
    asset, worldbody = mjcf.find("asset"), mjcf.find("worldbody")
    if ground_type == "plane":
        attributes = {"size": "1 1 1"}
    elif ground_type == "box":
        attributes = {"size": "1 1 0.1", "pos": "0 0 -0.1"}
    else:
        vertices = 2.0 * trimesh.creation.box().vertices * (1.0, 1.0, 0.1)
        ET.SubElement(asset, "mesh", name="ground", vertex=" ".join(map(str, vertices.flatten())))
        attributes = {"mesh": "ground", "pos": "0 0 -0.1"}
    add_ball()
    baseline = ET.fromstring(ET.tostring(mjcf))
    ET.SubElement(worldbody, "geom", attributes, type=ground_type)
    check_parity(
        baseline=baseline,
        tol=2e-6,
    )


@pytest.mark.parametrize("macro", ["frame", "replicate", "composite"])
def test_macro_elements(macro, mjcf, check_parity):
    worldbody = mjcf.find("worldbody")
    if macro == "composite":
        cable = ET.SubElement(
            worldbody, "composite", type="cable", curve="s 0 0", count="6 1 1", size="0.5", initial="none"
        )
        ET.SubElement(cable, "joint", kind="main", damping="0.01")
        ET.SubElement(cable, "geom", type="capsule", size="0.01", contype="0", conaffinity="0")
    else:
        parent = worldbody
        if macro == "replicate":
            parent = ET.SubElement(parent, "replicate", count="3", offset="0 0.5 0")
        parent = ET.SubElement(parent, "frame", pos="0 0 1", euler="0 0.5 0")
        body = ET.SubElement(parent, "body")
        ET.SubElement(body, "joint", axis="0 1 0")
        ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.02", contype="0", conaffinity="0")
    check_parity(
        n_steps=50,
    )


@pytest.mark.parametrize("recompute_inertia", [False, True])
@pytest.mark.parametrize(
    "attributes, mass",
    [
        (dict(), 8.0),
        (dict(density="300"), 2.4),
        (dict(mass="3"), 3.0),
        (dict(mass="3", contype="0", conaffinity="0"), 3.0),
    ],
)
def test_geom_mass(attributes, mass, recompute_inertia, mjcf, tol):
    body = ET.SubElement(mjcf.find("worldbody"), "body")
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "geom", {"type": "box", "size": "0.1 0.1 0.1", **attributes})

    scene = gs.Scene()
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(mjcf, encoding="unicode"),
            recompute_inertia=recompute_inertia,
        )
    )
    scene.build()
    assert_allclose(entity.get_mass(), mass, tol=tol)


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


@pytest.mark.parametrize(
    "material_attributes, geom_attributes, texture_name, color",
    [
        (dict(), dict(rgba="1 0 0 1"), "diffuse_texture", (1.0, 0.0, 0.0)),
        (dict(rgba="1 0 0 1"), dict(), "diffuse_texture", (1.0, 0.0, 0.0)),
        (dict(rgba="1 0 0 0.4"), dict(), "opacity_texture", (0.4,)),
        (
            dict(rgba="1 0 0 1"),
            dict(rgba="0 0 1 1"),
            "diffuse_texture",
            (0.0, 0.0, 1.0),
        ),
        (dict(metallic="0.8"), dict(), "metallic_texture", (0.8,)),
        (dict(roughness="0.2"), dict(), "roughness_texture", (0.2,)),
        (dict(emission="0.6"), dict(), "emissive_texture", (0.6, 0.6, 0.6)),
    ],
)
def test_material_attributes(material_attributes, geom_attributes, texture_name, color, mjcf):
    body = ET.SubElement(mjcf.find("worldbody"), "body")
    ET.SubElement(body, "joint")
    geom = ET.SubElement(body, "geom", {"size": "0.1", **geom_attributes})
    if material_attributes:
        ET.SubElement(mjcf.find("asset"), "material", {"name": "material", **material_attributes})
        geom.set("material", "material")

    scene = gs.Scene()
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(mjcf, encoding="unicode"),
        )
    )
    scene.build()
    (vgeom,) = entity.vgeoms
    texture = {
        "diffuse_texture": vgeom.vmesh.surface.diffuse_texture,
        "opacity_texture": vgeom.vmesh.surface.opacity_texture,
        "metallic_texture": vgeom.vmesh.surface.metallic_texture,
        "roughness_texture": vgeom.vmesh.surface.roughness_texture,
        "emissive_texture": vgeom.vmesh.surface.emissive_texture,
    }[texture_name]
    assert isinstance(texture, gs.textures.ColorTexture)
    # Colors are stored on 8 bits
    assert_allclose(texture.color, color, atol=5e-3)
