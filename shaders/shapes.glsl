// Ray-shape intersection. All shapes are convex, so each reduces to an entry
// distance and normal (tn, nn) and an exit distance and normal (tf, nf).

vec3 rotateY(vec3 v, float s, float c) {
    return vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

bool intersectShape(Prim p, vec3 o, vec3 d, out float tn, out float tf, out vec3 nn, out vec3 nf) {
    int shape = int(p.center.w);
    o -= p.center.xyz;

    if (shape == SHAPE_SPHERE) {
        float r = p.size.x;
        float b = dot(o, d);
        vec3 perp = o - b * d; // more precise than b*b - c for distant spheres
        float disc = r * r - dot(perp, perp);
        if (disc < 0.0) return false;
        float h = sqrt(disc);
        tn = -b - h;
        tf = -b + h;
        nn = (o + tn * d) / r;
        nf = (o + tf * d) / r;
    } else {
        float s = sin(p.size.w), c = cos(p.size.w);
        o = rotateY(o, -s, c);
        d = rotateY(d, -s, c);
        // Avoid 0 * inf in the slab tests.
        d = mix(d, vec3(1e-8), lessThan(abs(d), vec3(1e-8)));

        if (shape == SHAPE_BOX) {
            vec3 t0 = (-sign(d) * p.size.xyz - o) / d;
            vec3 t1 = ( sign(d) * p.size.xyz - o) / d;
            tn = max(t0.x, max(t0.y, t0.z));
            tf = min(t1.x, min(t1.y, t1.z));
            if (tn > tf) return false;
            nn = tn == t0.x ? vec3(-sign(d.x), 0, 0) : tn == t0.y ? vec3(0, -sign(d.y), 0) : vec3(0, 0, -sign(d.z));
            nf = tf == t1.x ? vec3( sign(d.x), 0, 0) : tf == t1.y ? vec3(0,  sign(d.y), 0) : vec3(0, 0,  sign(d.z));
        } else {
            float r = p.size.x, hh = p.size.y;
            float a = dot(d.xz, d.xz);
            float b = dot(o.xz, d.xz);
            float disc = b * b - a * (dot(o.xz, o.xz) - r * r);
            if (disc < 0.0) return false;
            float h = sqrt(disc);
            float s0 = (-b - h) / a, s1 = (-b + h) / a;
            float c0 = (-sign(d.y) * hh - o.y) / d.y;
            float c1 = ( sign(d.y) * hh - o.y) / d.y;
            tn = max(s0, c0);
            tf = min(s1, c1);
            if (tn > tf) return false;
            nn = s0 > c0 ? vec3((o.xz + tn * d.xz) / r, 0).xzy : vec3(0, -sign(d.y), 0);
            nf = s1 < c1 ? vec3((o.xz + tf * d.xz) / r, 0).xzy : vec3(0,  sign(d.y), 0);
        }
        nn = rotateY(nn, s, c);
        nf = rotateY(nf, s, c);
    }
    return true;
}
