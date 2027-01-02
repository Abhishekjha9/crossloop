import { Suspense, useMemo, useRef, useState, useEffect } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Environment, Lightformer, Float, RoundedBox, MeshTransmissionMaterial } from "@react-three/drei";
import * as THREE from "three";

function supportsWebGL(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return !!(window.WebGLRenderingContext && (canvas.getContext("webgl") || canvas.getContext("experimental-webgl")));
  } catch {
    return false;
  }
}

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(mq.matches);
    const onChange = () => setReduced(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);
  return reduced;
}

interface BarSpec {
  position: [number, number, number];
  rotation: [number, number, number];
  size: [number, number, number];
  glass?: boolean;
}

const BARS: BarSpec[] = [
  { position: [0, 0.6, 0], rotation: [0, 0, 0], size: [3.4, 0.55, 0.55] },
  { position: [0, -0.6, 0.2], rotation: [0, 0, Math.PI / 2], size: [3.0, 0.5, 0.5] },
  { position: [0.3, 0, -0.5], rotation: [0.5, 0.3, 0.2], size: [2.6, 0.42, 0.42], glass: true },
  { position: [-0.6, 0.1, 0.6], rotation: [-0.4, 0.6, -0.3], size: [2.2, 0.4, 0.4] },
  { position: [0.8, -0.3, 0.4], rotation: [0.9, -0.2, 0.5], size: [1.8, 0.36, 0.36], glass: true },
];

function Sculpture({ pointer, autoRotate }: { pointer: React.MutableRefObject<{ x: number; y: number }>; autoRotate: boolean }) {
  const group = useRef<THREE.Group>(null);
  const t0 = useRef(0);

  useFrame((_, delta) => {
    if (!group.current) return;
    if (autoRotate) t0.current += delta * 0.12;
    const targetY = t0.current + pointer.current.x * 0.35;
    const targetX = pointer.current.y * 0.2;
    group.current.rotation.y += (targetY - group.current.rotation.y) * 0.04;
    group.current.rotation.x += (targetX - group.current.rotation.x) * 0.04;
  });

  return (
    <group ref={group}>
      {BARS.map((bar, i) => (
        <RoundedBox key={i} args={bar.size} radius={0.16} smoothness={6} position={bar.position} rotation={bar.rotation}>
          {bar.glass ? (
            <MeshTransmissionMaterial
              color="#1a7350"
              thickness={0.6}
              roughness={0.08}
              transmission={1}
              ior={1.4}
              chromaticAberration={0.02}
              anisotropy={0.1}
              distortion={0.05}
              distortionScale={0.1}
              temporalDistortion={0}
              clearcoat={1}
            />
          ) : (
            <meshPhysicalMaterial
              color={i % 2 === 0 ? "#104d36" : "#1a7350"}
              metalness={1}
              roughness={0.22}
              clearcoat={1}
              clearcoatRoughness={0.12}
              reflectivity={0.9}
              envMapIntensity={1.4}
            />
          )}
        </RoundedBox>
      ))}
    </group>
  );
}

function Scene({ reducedMotion }: { reducedMotion: boolean }) {
  const pointer = useRef({ x: 0, y: 0 });

  return (
    <Canvas
      camera={{ position: [0, 0, 7], fov: 38 }}
      dpr={[1, 1.75]}
      gl={{ antialias: true, alpha: true }}
      onPointerMove={(e) => {
        if (reducedMotion) return;
        const rect = (e.target as HTMLElement).getBoundingClientRect();
        pointer.current.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.current.y = ((e.clientY - rect.top) / rect.height) * 2 - 1;
      }}
    >
      <ambientLight intensity={0.5} />
      <directionalLight position={[4, 5, 3]} intensity={1.6} color="#eafff4" />
      <pointLight position={[-4, -2, 2]} intensity={0.8} color="#1a7350" />
      <Suspense fallback={null}>
        {/* A fully procedural studio-lightformer environment — no HDRI fetch,
            so reflections render the same with or without network access. */}
        <Environment resolution={256}>
          <group>
            <Lightformer form="rect" intensity={2.2} color="#eafff4" position={[0, 3, -2]} scale={[6, 3, 1]} />
            <Lightformer form="rect" intensity={1.4} color="#ffffff" position={[-4, 1, 3]} rotation={[0, Math.PI / 3, 0]} scale={[3, 4, 1]} />
            <Lightformer form="rect" intensity={1.1} color="#8fe3c0" position={[4, -1, 2]} rotation={[0, -Math.PI / 3, 0]} scale={[3, 4, 1]} />
            <Lightformer form="ring" intensity={0.8} color="#ffffff" position={[0, -3, 2]} scale={4} />
          </group>
        </Environment>
        {reducedMotion ? (
          <Sculpture pointer={pointer} autoRotate={false} />
        ) : (
          <Float speed={1.1} rotationIntensity={0.25} floatIntensity={0.6}>
            <Sculpture pointer={pointer} autoRotate={true} />
          </Float>
        )}
      </Suspense>
    </Canvas>
  );
}

export default function HeroScene() {
  const reducedMotion = usePrefersReducedMotion();
  const webgl = useMemo(() => supportsWebGL(), []);

  if (!webgl) {
    return (
      <div className="hero-fallback" aria-hidden="true">
        <div className="hero-fallback-ribbon r1" />
        <div className="hero-fallback-ribbon r2" />
      </div>
    );
  }

  return (
    <div className="hero-scene-wrap">
      <Scene reducedMotion={reducedMotion} />
    </div>
  );
}
