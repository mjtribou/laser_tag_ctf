package ctf.lasertag.app

// The lighting follows simplepbr, which the desktop client uses, so that the arenas look alike.

private const val TONES = """
vec3 tones(vec3 c) {
    c = max(vec3(0.0), c * 0.7071 - 0.004);
    return (c * (6.2 * c + 0.5)) / (c * (6.2 * c + 1.7) + 0.06);
}
"""

private const val LIGHTING = """
precision highp float;
precision highp sampler2DArray;
precision highp sampler2DShadow;
uniform vec3 uEye;
uniform vec3 uLightFrom[2];
uniform vec3 uLightColor[2];
uniform vec3 uAmbient;
uniform vec3 uFog;
uniform float uFogDensity;
uniform sampler2DShadow uShadow;
in vec3 vPlace;
in vec3 vShadow;
out vec4 color;
$TONES
vec3 shade(vec3 base, float metal, float rough, vec3 n, vec3 glow) {
    vec3 toEye = uEye - vPlace;
    float far = length(toEye);
    vec3 v = toEye / max(far, 1e-4);
    vec3 paint = base * 0.96 * (1.0 - metal);
    vec3 shine = mix(vec3(0.04), base, metal);
    float a = max(rough * rough, 0.02);
    float a2 = a * a;
    float nv = max(abs(dot(n, v)), 1e-3);
    float sun = texture(uShadow, vShadow);
    vec3 light = (paint + shine) * uAmbient + glow;
    for (int i = 0; i < 2; i++) {
        vec3 l = uLightFrom[i];
        float nl = clamp(dot(n, l), 0.0, 1.0);
        if (nl <= 0.0) continue;
        vec3 h = normalize(l + v);
        float nh = clamp(dot(n, h), 0.0, 1.0);
        float vh = clamp(dot(v, h), 0.0, 1.0);
        vec3 f = shine + (1.0 - shine) * exp2((-5.55473 * vh - 6.98316) * vh);
        float g = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2));
        float d = nh * nh * (a2 - 1.0) + 1.0;
        vec3 both = paint / 3.14159 + f * g * a2 / (3.14159 * d * d);
        light += nl * uLightColor[i] * both * (i == 0 ? sun : 1.0);
    }
    return tones(mix(uFog, light, exp(-far * uFogDensity)));
}
"""

const val BLOCK_VERTEX = """
layout(location = 0) in vec4 aCell;
layout(location = 1) in vec4 aTexture;
layout(location = 2) in vec4 aTint;
uniform mat4 uCamera;
uniform mat4 uShadowCamera;
uniform float uGap;
uniform float uCube;
out vec3 vPlace;
out vec3 vShadow;
out vec3 vTexture;
out vec3 vTint;
flat out vec3 vNormal;
flat out vec3 vRight;
void main() {
    vPlace = aCell.xyz * uCube;
    // The sides are +x, -x, +y, -y, +z, -z. See Faces for which way is right on each.
    float axis = floor(aCell.w * 0.5 + 0.1);
    float way = 1.0 - 2.0 * (aCell.w - 2.0 * axis);
    vNormal = axis < 0.5 ? vec3(way, 0.0, 0.0) : axis < 1.5 ? vec3(0.0, way, 0.0) : vec3(0.0, 0.0, way);
    vRight = axis < 0.5 ? vec3(0.0, way, 0.0) : axis < 1.5 ? vec3(-way, 0.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vTexture = aTexture.xyz;
    vTint = aTint.rgb;
    vec4 s = uShadowCamera * vec4(vPlace + uGap * vNormal, 1.0);
    vShadow = s.xyz * 0.5 + 0.5;
    gl_Position = uCamera * vec4(vPlace, 1.0);
}
"""

const val BLOCK_FRAGMENT = """
$LIGHTING
uniform sampler2DArray uBase;
uniform sampler2DArray uNormal;
uniform sampler2DArray uGlow;
in vec3 vTexture;
in vec3 vTint;
flat in vec3 vNormal;
flat in vec3 vRight;
void main() {
    vec4 base = texture(uBase, vTexture);
    vec3 bump = texture(uNormal, vTexture).xyz * 2.0 - 1.0;
    vec3 n = normalize(vRight * bump.x + cross(vNormal, vRight) * bump.y + vNormal * max(bump.z, 0.1));
    color = vec4(shade(base.rgb * vTint, 0.0, base.a, n, texture(uGlow, vTexture).rgb), 1.0);
}
"""

const val SHADOW_VERTEX = """
layout(location = 0) in vec4 aCell;
uniform mat4 uShadowCamera;
uniform float uCube;
void main() { gl_Position = uShadowCamera * vec4(aCell.xyz * uCube, 1.0); }
"""

const val SHADOW_FRAGMENT = """
precision mediump float;
void main() {}
"""

const val MODEL_VERTEX = """
layout(location = 0) in vec3 aPlace;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexture;
layout(location = 3) in vec4 aTangent;
uniform mat4 uCamera;
uniform mat4 uShadowCamera;
uniform float uGap;
uniform mat4 uModel;
uniform mat3 uNormals;
out vec3 vPlace;
out vec3 vShadow;
out vec2 vTexture;
out vec3 vNormal;
out vec4 vTangent;
void main() {
    vec4 place = uModel * vec4(aPlace, 1.0);
    vPlace = place.xyz;
    vNormal = normalize(uNormals * aNormal);
    vTangent = vec4(mat3(uModel) * aTangent.xyz, aTangent.w);
    vTexture = aTexture;
    vShadow = (uShadowCamera * vec4(vPlace + uGap * vNormal, 1.0)).xyz * 0.5 + 0.5;
    gl_Position = uCamera * place;
}
"""

const val MODEL_FRAGMENT = """
$LIGHTING
uniform sampler2D uBase;    // colour, and how much of the team's colour to mix in
uniform sampler2D uDetail;  // normal x and y, roughness, metal
uniform sampler2D uGlow;
uniform vec3 uTeam;
uniform float uShine;  // of what glows
uniform float uFlash;
uniform float uAlpha;
// What the player has colours of their own for: up to two areas.
uniform vec4 uArea[2];  // how much counts of each of the marks in the texture, and of everything in the team's colour
uniform sampler2D uPalettes;  // a row for each palette
uniform vec2 uRow;      // which one each area has
uniform vec2 uLift;
uniform float uTurns;   // how often its colours go round along a side of the texture
in vec2 vTexture;
in vec3 vNormal;
in vec4 vTangent;
void main() {
    vec4 base = texture(uBase, vTexture);
    vec4 detail = texture(uDetail, vTexture);
    vec4 lit = texture(uGlow, vTexture);  // how much it glows, and the marks
    vec4 marks = vec4(lit.gba, base.a * (1.0 - lit.r));
    float first = dot(marks, uArea[0]); float second = dot(marks, uArea[1]);
    float along = (vTexture.x + vTexture.y) * uTurns;
    vec3 firstOwn = texture(uPalettes, vec2(along, uRow.x)).rgb;
    vec3 secondOwn = texture(uPalettes, vec2(along, uRow.y)).rgb;
    float plain = dot(base.rgb, vec3(1.0 / 3.0));
    vec3 paint = base.rgb * (1.0 - base.a + base.a * uTeam);
    paint = mix(paint, plain * uLift.x * firstOwn, first);
    paint = mix(paint, plain * uLift.y * secondOwn, second);
    vec2 bump = detail.xy * 2.0 - 1.0;
    vec3 n = normalize(vNormal);
    if (dot(vTangent.xyz, vTangent.xyz) > 1e-6) {
        vec3 t = normalize(vTangent.xyz - n * dot(n, vTangent.xyz));
        n = normalize(t * bump.x + cross(n, t) * vTangent.w * bump.y + n * sqrt(max(0.05, 1.0 - dot(bump, bump))));
    }
    if (dot(n, uEye - vPlace) < 0.0) n = reflect(n, normalize(uEye - vPlace));  // both sides are drawn
    vec3 glow = pow(lit.r, 2.2) * mix(pow(uTeam, vec3(1.7)), pow(secondOwn, vec3(1.7)), second) * uShine + uFlash * paint;
    color = vec4(shade(paint, detail.a, detail.b, n, glow), uAlpha);
}
"""

const val GLOW_VERTEX = """
layout(location = 0) in vec3 aPlace;
layout(location = 1) in vec4 aColor;
uniform mat4 uCamera;
uniform vec4 uTint;
uniform float uPoint;
out vec4 vColor;
void main() {
    vColor = aColor * uTint;
    gl_Position = uCamera * vec4(aPlace, 1.0);
    gl_PointSize = uPoint;
}
"""

const val GLOW_FRAGMENT = """
precision highp float;
in vec4 vColor;
out vec4 color;
$TONES
void main() { color = vec4(tones(vColor.rgb), vColor.a); }
"""

const val SIGN_VERTEX = """
uniform mat4 uCamera;
uniform vec3 uCentre;
uniform vec3 uRight;
uniform vec3 uUp;
out vec2 vTexture;
void main() {
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    vTexture = vec2(corner.x, 1.0 - corner.y);
    gl_Position = uCamera * vec4(uCentre + uRight * (corner.x - 0.5) + uUp * corner.y, 1.0);
}
"""

const val SIGN_FRAGMENT = """
precision mediump float;
uniform sampler2D uPicture;
uniform vec4 uTint;
in vec2 vTexture;
out vec4 color;
void main() { color = texture(uPicture, vTexture) * uTint; }
"""
