// One Euro filter (Casiez et al., 2012): strong smoothing when the finger is
// slow (removes shaking), light smoothing when it is fast (avoids lag).
class OneEuro {
  constructor(minCutoff, beta) {
    this.minCutoff = minCutoff
    this.beta = beta
  }

  next(value, seconds) {
    if (this.time === undefined || seconds <= this.time) {
      this.time ??= seconds
      this.value ??= value
      this.speed ??= 0
      return this.value
    }
    const dt = seconds - this.time
    const mix = (cutoff) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt))
    const a = mix(1)
    this.speed = a * ((value - this.value) / dt) + (1 - a) * this.speed
    const b = mix(this.minCutoff + this.beta * Math.abs(this.speed))
    this.value = b * value + (1 - b) * this.value
    this.time = seconds
    return this.value
  }
}

// Values are board units (0-1600), hence the small beta.
export function pointFilter() {
  const x = new OneEuro(1.2, 0.004)
  const y = new OneEuro(1.2, 0.004)
  return (px, py, ms) => [x.next(px, ms / 1000), y.next(py, ms / 1000)]
}
