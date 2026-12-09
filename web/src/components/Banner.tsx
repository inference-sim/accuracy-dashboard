/**
 * A persistent disclaimer banner for a view that is not showing a full `blis replay`'s figures.
 * Reuses the existing warn tokens (styles.css --warn-ink/--warn-bg/--warn-line, the same ones
 * .viewerror and .prov-mark.approx already use) rather than inventing new colors.
 */

export function EstimateBanner() {
  return (
    <div className="disclaimer-banner" role="note">
      Showing <strong>blis estimate</strong> figures: priced analytically (a reduced or timed
      form), not stepped through the event loop like a full <strong>blis replay</strong>. Faster,
      but a secondary figure — the dashboard&rsquo;s accuracy numbers are always the full run's.
    </div>
  )
}
