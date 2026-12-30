import xml.etree.ElementTree as ET

import pytest

from ..conftest import lazy_imports

# Imported on first use (see pytest_sessionstart in tests/conftest.py)
with lazy_imports():
    import mujoco
    import numpy as np
    import trimesh

    import genesis as gs
    import genesis.utils.mesh as mu
    from genesis.utils.misc import tensor_to_array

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
def check_parity(mjcf, show_viewer, tol):
    """Return a function simulating the model in both engines and comparing the generalized positions at every step.

    The control of an actuator with a position or velocity feedback is a position target in Genesis, and the one of an
    actuator without any is the joint force that its gain and its gear give. The baseline is the same model without the
    features under test. Each of its kinematic trees must move differently in MuJoCo, otherwise the comparison would
    hold whether or not Genesis reads the feature of that tree. A heterogeneous entity takes both models as variants.
    """
    parity_tol = tol

    def check_parity(
        *,
        baseline=None,
        is_heterogeneous=False,
        gravity="0 0 -9.81",
        qvel=0.0,
        ctrl=0.0,
        enable_mujoco_compatibility=True,
        tol=parity_tol,
    ):
        models_mjcf = [mjcf] if baseline is None else [baseline, mjcf]
        qpos_mj = []
        for model_mjcf in models_mjcf:
            model_mjcf.find("option").set("gravity", gravity)
            mj_model = mujoco.MjModel.from_xml_string(ET.tostring(model_mjcf, encoding="unicode"))
            mj_data = mujoco.MjData(mj_model)
            mj_data.qvel[:] = qvel
            if mj_model.nu:
                mj_data.ctrl[:] = ctrl
            qpos_mj.append([])
            for _ in range(100):
                mujoco.mj_step(mj_model, mj_data)
                qpos_mj[-1].append(mj_data.qpos.copy())
            mujoco.mj_forward(mj_model, mj_data)
        if baseline is not None:
            qpos_delta = np.abs(qpos_mj[1][-1] - qpos_mj[0][-1]) / np.maximum(20.0 * tol, 1e-5)
            joints_delta = np.maximum.reduceat(qpos_delta, mj_model.jnt_qposadr)
            joints_root_idx = mj_model.body_rootid[mj_model.jnt_bodyid]
            for i_root in np.unique(joints_root_idx):
                is_moved = joints_delta[joints_root_idx == i_root].max() > 1.0
                assert is_moved, f"The baseline of '{mj_model.body(i_root).name}' moves alike."

        is_implicit = mj_model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=mj_model.opt.timestep,
                gravity=mj_model.opt.gravity,
            ),
            rigid_options=gs.options.RigidOptions(
                integrator=gs.integrator.implicitfast if is_implicit else gs.integrator.Euler,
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
        morphs = [
            gs.morphs.MJCF(
                file=ET.tostring(model_mjcf, encoding="unicode"),
                default_armature=0.0,
                align=False,
            )
            for model_mjcf in models_mjcf
        ]
        entity = scene.add_entity(
            morph=morphs if is_heterogeneous else morphs[-1],
        )
        scene.build(n_envs=2)
        entity.set_dofs_velocity(qvel)
        ctrls_idx, outs_idx = mj_model.actuator_ctrladr, mj_model.actuator_outadr
        # Genesis ignores the actuators that take several controls
        actuators_idx = np.flatnonzero(np.diff(ctrls_idx, append=mj_model.nu) == 1)
        for i_a, i_ctrl, i_out in zip(actuators_idx, ctrls_idx[actuators_idx], outs_idx[actuators_idx], strict=True):
            joints_idx = mj_model.actuator_trnid[i_a, 0]
            gear = mj_model.actuator_gear[i_out, 0]
            if mj_model.actuator_trntype[i_a] == mujoco.mjtTrn.mjTRN_TENDON:
                wraps_start = mj_model.tendon_adr[joints_idx]
                joints_idx = mj_model.wrap_objid[wraps_start : wraps_start + mj_model.tendon_num[joints_idx]]
            elif mj_model.jnt_type[joints_idx] == mujoco.mjtJoint.mjJNT_FREE:
                gear = mj_model.actuator_gear[i_out]
            elif mj_model.jnt_type[joints_idx] == mujoco.mjtJoint.mjJNT_BALL:
                gear = mj_model.actuator_gear[i_out, :3]
            dofs_idx = np.atleast_1d(mj_model.jnt_dofadr[joints_idx])
            if np.ndim(gear):
                dofs_idx = dofs_idx + np.arange(len(gear))
            if mj_model.actuator_biastype[i_a] == mujoco.mjtBias.mjBIAS_NONE:
                entity.control_dofs_force(gear * mj_model.actuator_gainprm[i_a, 0] * mj_data.ctrl[i_ctrl], dofs_idx)
            else:
                # The target of a position feedback is relative to the initial position
                target = mj_data.ctrl[i_ctrl]
                if abs(mj_model.actuator_biasprm[i_a, 1]) > 0.0:
                    target = target - mj_model.actuator_length0[i_out]
                entity.control_dofs_position(target, dofs_idx)
        for step_qpos_mj in np.stack(qpos_mj if is_heterogeneous else qpos_mj[-1:], axis=1):
            scene.step()
            assert_allclose((tensor_to_array(entity.get_qpos()) - step_qpos_mj) / tol, 0.0, atol=1.0)
        return scene, entity, mj_data, qpos_mj

    return check_parity


@pytest.mark.parametrize("is_heterogeneous", [False, True])
def test_joint_attributes(is_heterogeneous, mjcf, add_arm, check_parity, tol):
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
            # The joint is past both limits at once
            ("hinge", dict(range="-0.05 0.15", margin="0.12")),
            ("hinge", dict(range="-1 0.1", solreflimit="-500 -10")),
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
    # A spring past half a turn, where the shortest rotation from the neutral orientation changes side
    joints.append((add_arm("wound_ball", "ball").find("joint"), dict(stiffness="1")))
    qvel.append(np.full((3,), 15.0))
    # A spring on each of two joints of a same link
    shared_link = add_arm("shared")
    ET.SubElement(shared_link, "joint", type="hinge", axis="0 0 1", stiffness="2", springref="0.2")
    joints.append((shared_link.find("joint"), dict(stiffness="5")))
    qvel.append(np.zeros((2,)))
    if is_heterogeneous:
        # The variants of an entity share a single root link, which no free joint can have as parent
        worldbody = mjcf.find("worldbody")
        root = ET.Element("body", name="root")
        for body in tuple(worldbody):
            worldbody.remove(body)
            if body.find("joint").get("type") != "free":
                # Close to the root, since the rounding error grows with the distance to the center of mass of the tree
                body.set("pos", "0 0 1")
                root.append(body)
        worldbody.append(root)
        qvel = [joint_qvel for joint_qvel in qvel if len(joint_qvel) != 6]
    baseline = ET.fromstring(ET.tostring(mjcf))
    for joint, attributes in joints:
        joint.attrib.update(attributes)

    _, entity, mj_data, _ = check_parity(
        baseline=baseline,
        is_heterogeneous=is_heterogeneous,
        gravity="4 0 -9",
        qvel=np.concatenate(qvel),
    )
    # The links are one step behind the generalized positions in compatibility mode, unless these are set
    entity.set_qpos(mj_data.qpos)
    assert_allclose(entity.get_potential_energy()[-1], mj_data.energy[0], tol=tol)


@pytest.mark.parametrize("enable_mujoco_compatibility", [False, True])
def test_body_gravcomp(enable_mujoco_compatibility, mjcf, add_arm, check_parity, tol):
    mjcf.find("option").set("integrator", "implicitfast")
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
        # Without compatibility the engines integrate a free body differently, so it agrees up to the truncation error
        tol=np.array([tol, *[tol if enable_mujoco_compatibility else 2e-3] * 7]),
    )


def test_free_body_dynamics(mjcf, check_parity, tol):
    mjcf.find("option").set("integrator", "implicitfast")
    # The principal inertias differ from each other, so the velocity products exert a torque
    inertial = dict(euler="0.5 0.2 0.1", mass="1.3", diaginertia="0.02 0.03 0.012")
    bodies = (("0 0 0", {}), ("0.03 0.02 -0.04", {}), ("0.03 0.02 -0.04", dict(armature="0.05", damping="0.3")))
    for i, (com, joint_attributes) in enumerate(bodies):
        body = ET.SubElement(mjcf.find("worldbody"), "body", pos=f"0 {i} 1", euler="0.3 0.7 0.2")
        ET.SubElement(body, "joint", type="free", **joint_attributes)
        ET.SubElement(body, "inertial", pos=com, **inertial)
        ET.SubElement(body, "geom", type="sphere", size="0.1", contype="0", conaffinity="0")
    # A child without mass leaves the integration of the body unchanged
    ET.SubElement(body, "body", pos="0.1 0 0")
    # The spinning box slides and tumbles on the plane
    ET.SubElement(mjcf.find("worldbody"), "geom", type="plane", pos="0 0 -1", size="5 5 1")
    body = ET.SubElement(mjcf.find("worldbody"), "body", pos=f"0 {len(bodies)} -0.91")
    ET.SubElement(body, "joint", type="free", armature="0.01", damping="0.1")
    ET.SubElement(body, "inertial", pos="0.03 0.02 -0.04", **inertial)
    ET.SubElement(body, "geom", type="box", size="0.2 0.15 0.1")
    qvel = np.tile([0.3, 0.1, 0.0, 12.0, -8.0, 15.0], len(bodies) + 1)
    scene, entity, _, (qpos_mj,) = check_parity(qvel=qvel)

    # The bodies of an environment move alike whatever the state of the other one
    scene.reset()
    entity.set_dofs_velocity(qvel, envs_idx=1)
    for _ in range(len(qpos_mj)):
        scene.step()
    assert_allclose(entity.get_qpos(envs_idx=1), qpos_mj[-1], tol=tol)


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
        ("general", dict(gear="2", gainprm="-3", ctrlrange="-0.1 0.05"), 0.2),
        ("position", dict(kp="5", ctrlrange="-0.1 0.2"), 0.5),
        ("position", dict(kp="5", ctrlrange="-0.2 0.1"), 0.5),
        ("position", dict(kp="5", ctrlrange="0.1 0.2"), 0.5),
    )
    # The joints of a tendon with several of them move together. The first one starts at its own reference position.
    tendons_coef = (("1",), ("-1",), ("0.5", "0.5"))
    for i in range(len(actuators)):
        # The control range of an actuator is absolute, whatever the initial position of the joint
        add_arm(f"joint_{i}", ref="0.3")
    add_arm("in_parent")
    for name in ("position_and_velocity", "bounded_away_from_zero", "powerless"):
        add_arm(name)
    add_arm("ball", "ball")
    add_arm("free", "free")
    for i, coefs in enumerate(tendons_coef):
        tendon = ET.SubElement(mjcf.find("tendon"), "fixed", name=f"tendon_{i}")
        for j, coef in enumerate(coefs):
            add_arm(f"tendon_{i}_joint_{j}", ref="0" if j else "0.2")
            ET.SubElement(tendon, "joint", joint=f"tendon_{i}_joint_{j}", coef=coef)
    # A tendon may list a joint several times before MuJoCo 3.17
    add_arm("repeated")
    tendon = ET.SubElement(mjcf.find("tendon"), "fixed", name="repeated_tendon")
    for coef in ("0.5", "1") if mujoco.mj_version() < 3017000 else ("1.5",):
        ET.SubElement(tendon, "joint", joint="repeated", coef=coef)
    baseline = ET.fromstring(ET.tostring(mjcf))

    actuator = mjcf.find("actuator")
    # An actuator taking several controls shifts those of the next ones. It applies no force, since Genesis ignores it.
    ET.SubElement(actuator, "orientation", joint="ball", kp="0")
    n_ignored_ctrls = 3
    for i, (actuator_type, attributes, _) in enumerate(actuators):
        ET.SubElement(actuator, actuator_type, attributes, joint=f"joint_{i}")
    ET.SubElement(actuator, "position", jointinparent="in_parent", kp="5", kv="0.2")
    # The actuator with a position feedback takes the target of the joint, whatever the order
    ET.SubElement(actuator, "velocity", joint="position_and_velocity", kv="0.2")
    ET.SubElement(actuator, "position", joint="position_and_velocity", kp="5")
    ET.SubElement(
        actuator, "general", joint="bounded_away_from_zero", gainprm="1", biastype="affine", ctrlrange="0.2 1"
    )
    ET.SubElement(actuator, "position", joint="bounded_away_from_zero", kp="5")
    ET.SubElement(actuator, "position", joint="powerless", kp="5", gear="0")
    ET.SubElement(actuator, "position", joint="powerless", kp="5")
    ET.SubElement(actuator, "motor", joint="ball", gear="0.1 0.3 -0.2 0 0 0")
    # The position feedback of a free joint measures a constant length
    ET.SubElement(actuator, "position", joint="free", kp="5", gear="1 0 2 0 0 0")
    for i in range(len(tendons_coef)):
        ET.SubElement(actuator, "position", tendon=f"tendon_{i}", kp="5", kv="0.2", forcerange="-2 1")
    ET.SubElement(actuator, "position", tendon="repeated_tendon", kp="5", kv="0.2")
    # The last actuator of each joint is the one a target drives, so the others stay at a control of zero
    shared_ctrl = (0.0, 0.5, 0.0, 0.5, 0.0, 0.5)
    scene, entity, *_ = check_parity(
        baseline=baseline,
        ctrl=np.array(
            [
                *(0.0 for _ in range(n_ignored_ctrls)),
                *(ctrl for *_, ctrl in actuators),
                0.5,
                *shared_ctrl,
                0.5,
                0.5,
                *(0.5 for _ in tendons_coef),
                0.5,
            ]
        ),
    )

    # Gains set by the user redefine the target, which the range of the actuator does not bound anymore
    dofs_idx = range(len(actuators) - 3, len(actuators))
    entity.set_dofs_kp(8.0, dofs_idx[0])
    entity.set_dofs_act_gain(8.0, dofs_idx[1])
    entity.set_dofs_act_bias(1.0, -8.0, 0.0, dofs_idx[2])
    entity.control_dofs_position(0.5, dofs_idx)
    scene.step()
    bias_const, bias_pos, _ = entity.get_dofs_act_bias(dofs_idx)
    # The positions are those the step started from in compatibility mode
    force = 0.5 * entity.get_dofs_act_gain(dofs_idx) + bias_const + bias_pos * entity.get_dofs_position(dofs_idx)
    assert_allclose(entity.get_dofs_control_force(dofs_idx), force, tol=tol)


def test_equality(mjcf, add_arm, check_parity):
    worldbody = mjcf.find("worldbody")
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
    )


def test_contact_attributes(mjcf, check_parity, tol):
    worldbody = mjcf.find("worldbody")
    refinements = []
    for i, (ground_attributes, ball_attributes) in enumerate(
        (
            (dict(condim="1"), dict(condim="1")),
            (dict(friction="0.05"), dict(friction="0.05")),
            (dict(solref="0.2 1"), dict()),
            (dict(solref="-500 -10"), dict()),
            (dict(solimp="0.05 0.1 0.1"), dict()),
            (dict(contype="0", conaffinity="0"), dict()),
            (dict(contype="2", conaffinity="2"), dict()),
            (dict(condim="1", friction="0.05"), dict(friction="0.02")),
            (dict(condim="3"), dict(friction="0.05", condim="1", priority="1")),
            (dict(friction="0.05", priority="1"), dict()),
            (dict(), dict(friction="0.05", priority="1")),
            (dict(), dict(solref="0.2 1", priority="1")),
            # A geom has a weight of its own before MuJoCo 4.1
            (dict(), dict(solref="0.2 1", **(dict(solmix="19") if mujoco.mj_version() < 4001000 else dict()))),
            # Two values of opposite signs stand for the default
            (dict(solref="0.2 1"), dict(solref="-1000", priority="1", friction="0.05")),
            # The coefficient of a geom applies as soon as the condim of the other one asks for it
            (dict(condim="3", friction="0.3 0.05 0.0001"), dict(condim="4")),
            (dict(condim="3", friction="0.3 0.005 0.05"), dict(condim="6")),
            (dict(condim="6", friction="0.3 0.05 0.05"), dict(condim="3", priority="1")),
        )
    ):
        ground = ET.SubElement(worldbody, "geom", type="box", size="1 0.4 0.1", pos=f"0 {i} -0.1", friction="0.3")
        body = ET.SubElement(worldbody, "body", name=f"ball_{i}", pos=f"0 {i} 0.099")
        ET.SubElement(body, "freejoint")
        ball = ET.SubElement(body, "geom", size="0.1", friction="0.3")
        # The last attribute is the one under test, the ones before it being what it acts on
        geom, attributes = (ball, ball_attributes) if ball_attributes else (ground, ground_attributes)
        *_, name = attributes
        refinements.append((geom, name, attributes[name]))
        for geom_, attributes_ in ((ground, ground_attributes), (ball, ball_attributes)):
            geom_.attrib.update({key: value for key, value in attributes_.items() if (geom_, key) != (geom, name)})
    vertices = 2.0 * trimesh.creation.box().vertices * (1.0, 1.0, 0.1)
    ET.SubElement(mjcf.find("asset"), "mesh", name="ground", vertex=" ".join(map(str, vertices.flatten())))
    # The plane spans the ground under every ball, so it lies far below the others
    grounds = (
        (dict(type="plane", size="1 1 1"), -5.0),
        (dict(type="mesh", mesh="ground"), 0.0),
        (dict(type="box", size="1 1 0.1"), 0.0),
    )
    for i, (_, z) in enumerate(grounds):
        body = ET.SubElement(worldbody, "body", name=f"ground_ball_{i}", pos=f"5 {3 * i} {z + 0.099}")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", size="0.1")
    baseline = ET.fromstring(ET.tostring(mjcf))
    for geom, name, value in refinements:
        geom.set(name, value)
    for i, (attributes, z) in enumerate(grounds):
        z_offset = 0.0 if attributes["type"] == "plane" else -0.1
        for model_mjcf in (mjcf, baseline) if i == len(grounds) - 1 else (mjcf,):
            ET.SubElement(model_mjcf.find("worldbody"), "geom", attributes, pos=f"5 {3 * i} {z + z_offset}")
    ET.SubElement(mjcf.find("contact"), "exclude", body1="world", body2=f"ground_ball_{len(grounds) - 1}")
    qvel = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 5.0], len(refinements) + len(grounds))
    balls_tol = np.full((len(refinements) + len(grounds), 7), tol)
    # The iterative contact detection on a mesh gives a normal that is slightly tilted
    balls_tol[-2] = 2e-3
    scene, entity, _, (qpos_mj_baseline, _) = check_parity(
        baseline=baseline,
        gravity="4 0 -9",
        qvel=qvel,
        tol=balls_tol.reshape((-1,)),
    )

    # A friction set by the user applies to a geom that the model states as frictionless. The baseline gives the same
    # friction to the first ball.
    (ball,) = entity.get_link("ball_0").geoms
    scene.reset()
    ball.set_friction(0.3)
    entity.set_dofs_velocity(qvel)
    for _ in range(100):
        scene.step()
    assert_allclose(entity.get_qpos()[..., :7], qpos_mj_baseline[-1][:7], tol=tol)

    # A stiffness stated along with a damping ratio
    with pytest.raises(gs.GenesisException):
        ball.set_sol_params([-100.0, 1.0, 0.9, 0.95, 0.001, 0.5, 2.0])


def test_macro_elements(mjcf, check_parity):
    worldbody = mjcf.find("worldbody")
    if mujoco.mj_version() < 4000000:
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
        masses.append(8.0 * mass)

    scene = gs.Scene()
    entities = [
        scene.add_entity(
            gs.morphs.MJCF(
                file=ET.tostring(mjcf, encoding="unicode"),
                scale=2.0,
                recompute_inertia=recompute_inertia,
            )
        )
        for recompute_inertia in (False, True)
    ]
    scene.build()
    for entity in entities:
        assert_allclose([link.get_mass() for link in entity.links if link.n_dofs], masses, tol=tol)


def test_attached_model(tmp_path, tol):
    (tmp_path / "parts").mkdir()
    trimesh.creation.box((0.2, 0.4, 0.6)).export(tmp_path / "parts" / "part.obj")
    part = ET.Element("mujoco")
    ET.SubElement(ET.SubElement(part, "asset"), "mesh", name="part", file="part.obj")
    part_body = ET.SubElement(ET.SubElement(part, "worldbody"), "body", name="part")
    ET.SubElement(part_body, "joint", name="part_joint", range="-1 1")
    ET.SubElement(part_body, "geom", type="mesh", mesh="part")
    ET.ElementTree(part).write(tmp_path / "parts" / "part.xml")
    # The attached model is declared in an included file, whose directory its path is relative to
    assets = ET.Element("mujoco")
    ET.SubElement(ET.SubElement(assets, "asset"), "model", name="part", file="part.xml")
    ET.ElementTree(assets).write(tmp_path / "parts" / "assets.xml")

    main = ET.Element("mujoco")
    ET.SubElement(main, "compiler", angle="radian")
    ET.SubElement(main, "include", file="parts/assets.xml")
    body = ET.SubElement(ET.SubElement(main, "worldbody"), "body", name="main")
    ET.SubElement(body, "joint", name="main_joint", range="-1 1")
    ET.SubElement(body, "geom", type="box", size="0.1 0.1 0.1")
    ET.SubElement(body, "attach", model="part", body="part", prefix="attached_")
    ET.ElementTree(main).write(tmp_path / "main.xml")

    # The floor of the time constant stays below every default at this timestep
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.001,
        )
    )
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=str(tmp_path / "main.xml"),
        )
    )
    scene.build()
    main_joint, attached_joint = (entity.get_joint(name) for name in ("main_joint", "attached_part_joint"))
    # A time constant that neither model states takes the same default in both
    assert_allclose(attached_joint.get_sol_params(), main_joint.get_sol_params(), tol=tol)
    (attached_geom,) = attached_joint.link.geoms
    aabb = attached_geom.get_AABB()
    # MuJoCo stores the vertices of a mesh in single precision
    assert_allclose(aabb[1] - aabb[0], (0.2, 0.4, 0.6), tol=2e-7)


def test_material_attributes(mjcf):
    colors = []
    for i, (material_attributes, geom_attributes, texture_name, color) in enumerate(
        (
            (None, dict(rgba="1 0 0 1"), "diffuse_texture", (1.0, 0.0, 0.0)),
            (dict(rgba="1 0 0 1"), dict(), "diffuse_texture", (1.0, 0.0, 0.0)),
            (dict(rgba="1 0 0 1"), dict(rgba="0 0 1 1"), "diffuse_texture", (0.0, 0.0, 1.0)),
            (dict(rgba="1 0 0 0.4"), dict(), "opacity_texture", (0.4,)),
            (dict(shininess="0.3"), dict(), "roughness_texture", (mu.glossiness_to_roughness(0.3 * 128.0),)),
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
