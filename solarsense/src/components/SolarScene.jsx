import { useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { ContactShadows, Float, OrbitControls, Sparkles } from "@react-three/drei";

// Pulsing low-poly sun with a warm point light.
function Sun() {
  const core = useRef();
  const halo = useRef();
  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    core.current.scale.setScalar(1 + Math.sin(t * 1.4) * 0.03);
    halo.current.material.opacity = 0.32 + Math.sin(t * 1.4) * 0.07;
  });
  return (
    <group position={[-3.4, 2.9, -3.5]}>
      <mesh ref={core}>
        <sphereGeometry args={[0.9, 32, 32]} />
        <meshBasicMaterial color="#fbbf24" toneMapped={false} />
      </mesh>
      <mesh ref={halo} scale={1.9}>
        <sphereGeometry args={[0.9, 32, 32]} />
        <meshBasicMaterial color="#fdba74" transparent opacity={0.32} toneMapped={false} depthWrite={false} />
      </mesh>
      <pointLight color="#f59e0b" intensity={28} distance={22} decay={2} />
    </group>
  );
}

// 4×3 solar array. Panel faces track the sun with a gentle sine oscillation.
function PanelField() {
  const group = useRef();
  const spots = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) spots.push([c * 1.55 - 2.3, r * 1.35 - 1.3]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    group.current.children.forEach((panel, i) => {
      panel.children[0].rotation.x = -0.52 + Math.sin(t * 0.5 + i * 0.6) * 0.07;
    });
    group.current.position.y = -0.55 + Math.sin(t * 0.8) * 0.03;
  });

  return (
    <group ref={group} position={[0.6, -0.55, 0.4]}>
      {spots.map(([x, z], i) => (
        <group key={i} position={[x, 0, z]}>
          {/* tilting head: frame + photovoltaic face */}
          <group position={[0, 0.28, 0]} rotation={[-0.52, 0, 0]}>
            <mesh>
              <boxGeometry args={[1.25, 0.07, 0.85]} />
              <meshStandardMaterial color="#16324f" metalness={0.55} roughness={0.4} />
            </mesh>
            <mesh position={[0, 0.045, 0]}>
              <boxGeometry args={[1.13, 0.015, 0.73]} />
              <meshStandardMaterial
                color="#38bdf8"
                metalness={0.85}
                roughness={0.18}
                emissive="#0ea5e9"
                emissiveIntensity={0.3}
              />
            </mesh>
          </group>
          {/* static mounting pole */}
          <mesh position={[0, -0.05, 0]}>
            <cylinderGeometry args={[0.035, 0.05, 0.55, 10]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.6} roughness={0.5} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

function Clouds() {
  const puff = (
    <meshStandardMaterial color="#ffffff" roughness={1} transparent opacity={0.95} />
  );
  return (
    <>
      <Float speed={1.6} floatIntensity={1.4} rotationIntensity={0} position={[-1.6, 3.5, -2.2]}>
        <group>
          <mesh>{<sphereGeometry args={[0.55, 20, 20]} />}{puff}</mesh>
          <mesh position={[0.55, -0.08, 0]}>{<sphereGeometry args={[0.4, 20, 20]} />}{puff}</mesh>
          <mesh position={[-0.55, -0.1, 0]}>{<sphereGeometry args={[0.36, 20, 20]} />}{puff}</mesh>
        </group>
      </Float>
      <Float speed={1.1} floatIntensity={1.1} rotationIntensity={0} position={[2.6, 4, -3]}>
        <group scale={0.7}>
          <mesh>{<sphereGeometry args={[0.55, 20, 20]} />}{puff}</mesh>
          <mesh position={[0.5, -0.06, 0]}>{<sphereGeometry args={[0.38, 20, 20]} />}{puff}</mesh>
        </group>
      </Float>
    </>
  );
}

function Ground() {
  return (
    <mesh rotation-x={-Math.PI / 2} position={[0, -0.62, 0]}>
      <circleGeometry args={[8.5, 48]} />
      <meshStandardMaterial color="#d9ecdd" roughness={1} />
    </mesh>
  );
}

// Lazy-loaded by Hero — three.js stays out of the initial bundle.
export default function SolarScene() {
  return (
    <Canvas
      dpr={[1, 1.75]}
      camera={{ position: [6.4, 3.6, 8.2], fov: 38 }}
      gl={{ antialias: true, alpha: true }}
      aria-hidden="true"
    >
      <ambientLight intensity={0.75} />
      <hemisphereLight args={["#bbf7d0", "#166534", 0.35]} />
      <directionalLight position={[6, 9, 4]} intensity={1.4} color="#fff7ed" />
      <Sun />
      <PanelField />
      <Clouds />
      <Ground />
      <Sparkles count={70} scale={[11, 5, 7]} position={[0, 2, 0]} size={3} speed={0.35} color="#fbbf24" opacity={0.7} />
      <ContactShadows position={[0, -0.6, 0]} scale={15} blur={2.6} far={4} opacity={0.45} color="#334155" />
      <OrbitControls
        makeDefault
        autoRotate
        autoRotateSpeed={0.9}
        enableZoom={false}
        enablePan={false}
        enableDamping
        minPolarAngle={0.7}
        maxPolarAngle={1.42}
      />
    </Canvas>
  );
}
