/* ThreeUI-Inspired Interactive WebGL + Custom GLSL Shader Hero for FITFORM */

import * as THREE from "/static/vendor/three/three.module.js";

const canvas = document.getElementById("heroThreeCanvas");

if (canvas) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(44, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(0, 0.15, 7.6);

  // Main hero sculpture positioned boldly on the right side
  const heroGroup = new THREE.Group();
  heroGroup.position.set(2.1, -0.05, 0);
  scene.add(heroGroup);

  // 1. Custom GLSL Displaced Liquid-Obsidian Kinetic Core (ThreeUI Shader Aesthetic)
  const vertexShader = /* glsl */ `
    uniform float uTime;
    uniform vec2 uMouse;
    varying vec3 vNormal;
    varying vec3 vViewPos;
    varying float vDisplacement;

    // Smooth organic 3D wave displacement
    float wave(vec3 p, float t) {
      float w1 = sin(p.x * 2.4 + t * 1.15) * cos(p.y * 2.1 - t * 0.85);
      float w2 = sin(p.z * 2.8 + t * 0.95) * cos(p.x * 1.7 + p.y * 1.6);
      float w3 = sin((p.x + p.y + p.z) * 1.9 - t * 1.4) * 0.45;
      return (w1 + w2 + w3) * 0.14;
    }

    void main() {
      vec3 pos = position;
      float disp = wave(pos, uTime);
      pos += normal * disp;

      // Subtle mouse pull
      pos.x += uMouse.x * 0.12 * normal.z;
      pos.y += uMouse.y * 0.12 * normal.z;

      vDisplacement = disp;
      vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
      vViewPos = -mvPosition.xyz;
      vNormal = normalize(normalMatrix * normal);
      gl_Position = projectionMatrix * mvPosition;
    }
  `;

  const fragmentShader = /* glsl */ `
    uniform float uTime;
    varying vec3 vNormal;
    varying vec3 vViewPos;
    varying float vDisplacement;

    void main() {
      vec3 N = normalize(vNormal);
      vec3 V = normalize(vViewPos);
      float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.75);

      // Base obsidian graphite metallic body
      vec3 baseDark = vec3(0.035, 0.042, 0.058);
      vec3 volt = vec3(0.831, 1.0, 0.0);     // #d4ff00 Electric Volt
      vec3 cyan = vec3(0.0, 0.94, 1.0);      // #00f0ff Laser Cyan
      vec3 crimson = vec3(1.0, 0.18, 0.33);  // #ff2e55 Signal Crimson

      // Specular key light
      vec3 L = normalize(vec3(0.7, 0.85, 1.0));
      vec3 H = normalize(L + V);
      float spec = pow(max(dot(N, H), 0.0), 42.0);

      float band = 0.5 + 0.5 * sin(vDisplacement * 14.0 + uTime * 1.2);
      vec3 rimColor = mix(volt, cyan, band);
      vec3 highlight = mix(rimColor, crimson, smoothstep(0.65, 1.0, fresnel) * 0.28);

      vec3 col = baseDark;
      col += rimColor * fresnel * 1.25;
      col += highlight * spec * 0.9;
      col += volt * smoothstep(0.09, 0.24, vDisplacement) * 0.18;

      gl_FragColor = vec4(col, 0.96);
    }
  `;

  const coreUniforms = {
    uTime: { value: 0 },
    uMouse: { value: new THREE.Vector2(0, 0) },
  };

  const coreGeo = new THREE.IcosahedronGeometry(1.48, 36);
  const coreMat = new THREE.ShaderMaterial({
    vertexShader,
    fragmentShader,
    uniforms: coreUniforms,
    transparent: true,
  });
  const coreMesh = new THREE.Mesh(coreGeo, coreMat);
  heroGroup.add(coreMesh);

  // 2. Crisp Wireframe Cage Overlay (Precision Technical Mesh)
  const cageGeo = new THREE.IcosahedronGeometry(1.74, 2);
  const cageMat = new THREE.MeshBasicMaterial({
    color: 0xd4ff00,
    wireframe: true,
    transparent: true,
    opacity: 0.16,
  });
  const cageMesh = new THREE.Mesh(cageGeo, cageMat);
  heroGroup.add(cageMesh);

  // 3. Three Elliptical Anthropometric Scan Rings (Shoulder / Waist / Hip metaphor)
  function createEllipticalRing(rx, rz, colorHex, opacity) {
    const pts = [];
    const segs = 96;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(a) * rx, 0, Math.sin(a) * rz));
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity });
    return new THREE.Line(geo, mat);
  }

  const ringShoulder = createEllipticalRing(2.55, 1.75, 0x00f0ff, 0.72);
  ringShoulder.rotation.set(0.55, 0.2, 0.24);
  heroGroup.add(ringShoulder);

  const ringWaist = createEllipticalRing(2.15, 1.55, 0xd4ff00, 0.85);
  ringWaist.rotation.set(-0.48, 0.1, -0.32);
  heroGroup.add(ringWaist);

  const ringHip = createEllipticalRing(2.38, 1.82, 0xff2e55, 0.55);
  ringHip.rotation.set(1.12, -0.35, 0.48);
  heroGroup.add(ringHip);

  // 4. Floating Kinetic Biometric Particle Field
  const pCount = 520;
  const pPos = new Float32Array(pCount * 3);
  for (let i = 0; i < pCount; i++) {
    const r = 2.4 + Math.random() * 4.8;
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    pPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    pPos[i * 3 + 1] = r * Math.cos(phi) * 0.75;
    pPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
  const pMat = new THREE.PointsMaterial({
    color: 0xd4ff00,
    size: 0.032,
    transparent: true,
    opacity: 0.55,
  });
  const particles = new THREE.Points(pGeo, pMat);
  heroGroup.add(particles);

  // Mouse Parallax
  const targetMouse = { x: 0, y: 0 };
  window.addEventListener("pointermove", (e) => {
    targetMouse.x = (e.clientX / window.innerWidth) * 2 - 1;
    targetMouse.y = -((e.clientY / window.innerHeight) * 2 - 1);
  });

  function handleResize() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    // Shift sculpture smoothly on mobile screens
    heroGroup.position.x = w < 960 ? 0.0 : 2.15;
    heroGroup.scale.setScalar(w < 960 ? 0.78 : 1.0);
  }
  handleResize();
  window.addEventListener("resize", handleResize);

  const clock = new THREE.Clock();
  function animate() {
    requestAnimationFrame(animate);
    const t = clock.getElapsedTime();
    coreUniforms.uTime.value = t;
    coreUniforms.uMouse.value.x += (targetMouse.x - coreUniforms.uMouse.value.x) * 0.06;
    coreUniforms.uMouse.value.y += (targetMouse.y - coreUniforms.uMouse.value.y) * 0.06;

    coreMesh.rotation.y = t * 0.22 + coreUniforms.uMouse.value.x * 0.35;
    coreMesh.rotation.x = t * 0.1 + coreUniforms.uMouse.value.y * 0.25;

    cageMesh.rotation.y = -t * 0.14;
    cageMesh.rotation.z = t * 0.09;

    ringShoulder.rotation.y = t * 0.28;
    ringWaist.rotation.y = -t * 0.34;
    ringHip.rotation.z = t * 0.22;

    particles.rotation.y = t * 0.05;
    particles.rotation.x = coreUniforms.uMouse.value.y * 0.15;

    renderer.render(scene, camera);
  }
  animate();
}
