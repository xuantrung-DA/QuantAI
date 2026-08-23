import { useEffect, useRef, useState } from "react";

interface Particle {
  x: number;
  y: number;
  anchorX: number;
  anchorY: number;
  vx: number;
  vy: number;
  radius: number;
  phase: number;
  progress: number;
  floatAmplitude: number;
  floatSpeed: number;
  swayAmplitude: number;
  swaySpeed: number;
  sizeAmplitude: number;
  sizeSpeed: number;
  gold: boolean;
  major: boolean;
}

function particleCount(width: number): number {
  if (width < 600) return 42;
  if (width < 1024) return 72;
  return Math.min(126, Math.max(92, Math.floor(width / 14)));
}

export function ParticlePriceNetwork() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [manualOverride, setManualOverride] = useState(false);
  const [motionEnabled, setMotionEnabled] = useState(() =>
    typeof window === "undefined"
      ? true
      : !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const syncPreference = () => {
      if (!manualOverride) setMotionEnabled(!media.matches);
    };
    media.addEventListener("change", syncPreference);
    syncPreference();
    return () => media.removeEventListener("change", syncPreference);
  }, [manualOverride]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) return;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let particles: Particle[] = [];
    let frame = 0;
    // Start an active tab immediately. The visibility listener still cancels work as
    // soon as the page becomes hidden.
    let running = true;
    let pointerX = 0;
    let pointerY = 0;
    let lastTime = 0;

    const makeParticles = () => {
      const count = particleCount(width);
      particles = Array.from({ length: count }, (_, index) => {
        const progress = index / Math.max(count - 1, 1);
        const band = (index % 7) - 3;
        const anchorX = width * (0.02 + progress * 0.96);
        const primaryWave = Math.sin(progress * Math.PI * 5.1) * height * 0.105;
        const secondaryWave = Math.sin(progress * Math.PI * 11 + index) * height * 0.022;
        const anchorY = height * 0.47 + primaryWave + secondaryWave + band * height * 0.035;
        const major = index % 17 === 0;
        return {
          x: anchorX + (Math.random() - 0.5) * 38,
          y: anchorY + (Math.random() - 0.5) * 70,
          anchorX,
          anchorY,
          vx: (Math.random() - 0.5) * 0.13,
          vy: (Math.random() - 0.5) * 0.13,
          radius: major ? 2.1 : 0.7 + Math.random() * 0.85,
          phase: Math.random() * Math.PI * 2,
          progress,
          floatAmplitude: major ? 30 + Math.random() * 20 : 16 + Math.random() * 28,
          floatSpeed: 0.0007 + Math.random() * 0.0006,
          swayAmplitude: major ? 14 + Math.random() * 13 : 7 + Math.random() * 18,
          swaySpeed: 0.00035 + Math.random() * 0.00045,
          sizeAmplitude: major ? 0.78 : 0.45 + Math.random() * 0.27,
          sizeSpeed: 0.002 + Math.random() * 0.002,
          gold: index % 11 === 0 || index % 19 === 0,
          major,
        };
      });
    };

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      width = rect.width;
      height = rect.height;
      dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      makeParticles();
      // Paint a complete frame immediately. This is also the static fallback for
      // background/headless tabs where requestAnimationFrame may be suspended.
      draw(performance.now());
    };

    const draw = (time = 0) => {
      context.clearRect(0, 0, width, height);
      context.save();
      context.globalCompositeOperation = "lighter";

      if (motionEnabled) {
        for (const particle of particles) {
          const targetX = particle.anchorX + Math.sin(time * particle.swaySpeed + particle.phase) * particle.swayAmplitude;
          const networkWave = Math.sin(time * 0.00042 + particle.progress * Math.PI * 8) * 13;
          const targetY = particle.anchorY + Math.cos(time * particle.floatSpeed + particle.phase) * particle.floatAmplitude + networkWave;
          const attraction = particle.major ? 0.013 : 0.009;
          particle.vx += (targetX - particle.x) * attraction;
          particle.vy += (targetY - particle.y) * attraction;
          particle.vx *= 0.86;
          particle.vy *= 0.86;
          particle.x += particle.vx + pointerX * (particle.major ? 0.009 : 0.003);
          particle.y += particle.vy + pointerY * (particle.major ? 0.009 : 0.003);
        }
      }

      const threshold = width < 600 ? 75 : 105;
      for (let i = 0; i < particles.length; i += 1) {
        for (let j = i + 1; j < particles.length; j += 1) {
          const a = particles[i];
          const b = particles[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const distance = Math.hypot(dx, dy);
          if (distance < threshold) {
            const shimmer = !motionEnabled ? 0.8 : 0.62 + Math.sin(time * 0.0018 + a.phase + b.phase) * 0.3;
            const opacity = (1 - distance / threshold) * 0.2 * shimmer;
            const gradient = context.createLinearGradient(a.x, a.y, b.x, b.y);
            gradient.addColorStop(0, a.gold ? `rgba(242,169,60,${opacity})` : `rgba(78,158,240,${opacity})`);
            gradient.addColorStop(1, b.gold ? `rgba(255,217,142,${opacity})` : `rgba(139,127,232,${opacity})`);
            context.beginPath();
            context.moveTo(a.x, a.y);
            context.quadraticCurveTo((a.x + b.x) / 2, (a.y + b.y) / 2 - distance * 0.04, b.x, b.y);
            context.strokeStyle = gradient;
            context.lineWidth = 0.65;
            context.stroke();
          }
        }
      }

      for (const particle of particles) {
        const pulse = !motionEnabled
          ? 1
          : 1 + Math.sin(time * particle.sizeSpeed + particle.phase) * particle.sizeAmplitude;
        const flowProgress = (time * 0.00012) % 1;
        const flowDistance = Math.min(
          Math.abs(particle.progress - flowProgress),
          1 - Math.abs(particle.progress - flowProgress),
        );
        const isFlowPulse = motionEnabled && flowDistance < 0.024;
        if (isFlowPulse) {
          const ringProgress = 1 - flowDistance / 0.024;
          context.beginPath();
          context.arc(particle.x, particle.y, particle.radius * 2.3 + 5 * ringProgress, 0, Math.PI * 2);
          context.strokeStyle = particle.gold
            ? `rgba(255,217,142,${0.34 * ringProgress})`
            : `rgba(78,158,240,${0.31 * ringProgress})`;
          context.lineWidth = 0.8;
          context.shadowBlur = 14;
          context.shadowColor = particle.gold ? "#F2A93C" : "#4E9EF0";
          context.stroke();
        }
        context.beginPath();
        context.arc(particle.x, particle.y, Math.max(0.35, particle.radius * pulse), 0, Math.PI * 2);
        context.fillStyle = particle.gold
          ? "rgba(255,217,142,.94)"
          : particle.major
            ? "rgba(78,158,240,.98)"
            : "rgba(179,157,255,.82)";
        context.shadowBlur = particle.major || isFlowPulse ? 20 : 9;
        context.shadowColor = particle.gold ? "#F2A93C" : "#4E9EF0";
        context.fill();
      }
      context.restore();
    };

    const animate = (time: number) => {
      if (!running) return;
      if (time - lastTime >= 1000 / 50) {
        draw(time);
        lastTime = time;
      }
      frame = requestAnimationFrame(animate);
    };

    const onPointer = (event: PointerEvent) => {
      pointerX = (event.clientX / Math.max(width, 1) - 0.5) * 2;
      pointerY = (event.clientY / Math.max(height, 1) - 0.5) * 2;
    };
    const onVisibility = () => {
      running = !document.hidden;
      cancelAnimationFrame(frame);
      if (running && motionEnabled) frame = requestAnimationFrame(animate);
    };
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas);
    window.addEventListener("pointermove", onPointer, { passive: true });
    document.addEventListener("visibilitychange", onVisibility);
    resize();
    if (motionEnabled && running) frame = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(frame);
      resizeObserver.disconnect();
      window.removeEventListener("pointermove", onPointer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [motionEnabled]);

  const toggleMotion = () => {
    setManualOverride(true);
    setMotionEnabled((enabled) => !enabled);
  };

  return (
    <>
      <canvas ref={canvasRef} className="particle-network" aria-hidden="true" data-motion={motionEnabled ? "on" : "off"} />
      <button
        type="button"
        className={`motion-control ${motionEnabled ? "motion-on" : ""}`}
        onClick={toggleMotion}
        aria-pressed={motionEnabled}
        aria-label={`${motionEnabled ? "Disable" : "Enable"} particle network animation`}
      >
        <span className="motion-bars" aria-hidden="true"><i/><i/><i/></span>
        <span>DYNAMIC NETWORK</span>
        <strong>{motionEnabled ? "ON" : "OFF"}</strong>
      </button>
    </>
  );
}
