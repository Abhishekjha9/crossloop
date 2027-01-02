export default function Logo({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect x="1" y="1" width="26" height="26" rx="8" fill="url(#cl-logo-grad)" />
      <path
        d="M9 9H19V12.2H12.2V19H9V9Z"
        fill="#f3fbf6"
      />
      <path
        d="M19 19H9V15.8H15.8V9H19V19Z"
        fill="#f3fbf6"
        fillOpacity="0.55"
      />
      <defs>
        <linearGradient id="cl-logo-grad" x1="1" y1="1" x2="27" y2="27" gradientUnits="userSpaceOnUse">
          <stop stopColor="#1a7350" />
          <stop offset="1" stopColor="#09291d" />
        </linearGradient>
      </defs>
    </svg>
  );
}
