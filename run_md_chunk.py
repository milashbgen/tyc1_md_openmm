import os
from openmm import (
    LangevinMiddleIntegrator,
    MonteCarloBarostat,
    Platform,
    unit,
)
from openmm.app import (
    CheckpointReporter,
    DCDReporter,
    ForceField,
    HBonds,
    Modeller,
    PDBFile,
    PME,
    Simulation,
    StateDataReporter,
)

VARIANT = "wt"            # Change to "mut_A33A" for the mutant
CHUNK_INDEX = 0         # Change to 1, 2, 3, ... for later chunks
CHUNK_NS = 5.0          # 5 ns per chunk (~37 min at 195 ns/day)
REPORT_INTERVAL = 5_000 # Save every 10 ps at 2 fs

INPUT_DIR = "/kaggle/input/datasets/milashb/tyc1-structures"
OUT_DIR = "/kaggle/working"
os.makedirs(OUT_DIR, exist_ok=True)

PDB_MAP = {
    "wt": os.path.join(INPUT_DIR, "tyc1_clean.pdb"),
    "mut_A33A": os.path.join(INPUT_DIR, "tyc1_mut_A33A.pdb"),
}

prefix = os.path.join(OUT_DIR, f"tyc1_{VARIANT}_c{CHUNK_INDEX}")
prev_chk = os.path.join(OUT_DIR, f"tyc1_{VARIANT}_c{CHUNK_INDEX - 1}_end.chk")

pdb = PDBFile(PDB_MAP[VARIANT])
forcefield = ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
modeller = Modeller(pdb.topology, pdb.positions)
modeller.addSolvent(
    forcefield,
    padding=1.0 * unit.nanometer,
    ionicStrength=0.15 * unit.molar,
)

system = forcefield.createSystem(
    modeller.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0 * unit.nanometer,
    constraints=HBonds,
)
system.addForce(MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))

integrator = LangevinMiddleIntegrator(
    300.0 * unit.kelvin,
    1.0 / unit.picosecond,
    2.0 * unit.femtoseconds,
)

available = {
    Platform.getPlatform(i).getName()
    for i in range(Platform.getNumPlatforms())
}
for name in ("CUDA", "OpenCL", "CPU"):
    if name in available:
        platform = Platform.getPlatformByName(name)
        break

print(f"[{VARIANT} | chunk {CHUNK_INDEX}] Platform: {platform.getName()}")
simulation = Simulation(modeller.topology, system, integrator, platform)

if CHUNK_INDEX == 0:
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy(maxIterations=1000)
    simulation.context.setVelocitiesToTemperature(300.0 * unit.kelvin)
    simulation.step(50_000)
else:
    if not os.path.exists(prev_chk):
        raise FileNotFoundError(f"Missing checkpoint: {prev_chk}")
    simulation.loadCheckpoint(prev_chk)

prod_steps = int(round((CHUNK_NS * 1_000_000.0) / 2.0))
simulation.reporters.append(
    StateDataReporter(
        f"{prefix}.csv",
        reportInterval=REPORT_INTERVAL,
        step=True,
        time=True,
        potentialEnergy=True,
        temperature=True,
        volume=True,
        speed=True,
    )
)
simulation.reporters.append(DCDReporter(f"{prefix}.dcd", reportInterval=REPORT_INTERVAL))
simulation.reporters.append(
    CheckpointReporter(f"{prefix}_mid.chk", reportInterval=REPORT_INTERVAL * 100)
)

simulation.step(prod_steps)
end_chk = os.path.join(OUT_DIR, f"tyc1_{VARIANT}_c{CHUNK_INDEX}_end.chk")
simulation.saveCheckpoint(end_chk)
print(f"[{VARIANT} | chunk {CHUNK_INDEX}] Done! Saved {prefix}.dcd, {prefix}.csv, and {end_chk}")
