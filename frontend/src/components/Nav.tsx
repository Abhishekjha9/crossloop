import { NavLink } from "./Router";

const LINKS = [
  { to: "/", label: "Overview" },
  { to: "/play", label: "Play" },
  { to: "/replay", label: "Agent Replay" },
  { to: "/learning", label: "Learning" },
];

export default function Nav() {
  return (
    <nav className="topnav">
      <div className="topnav-inner">
        <a href="#/" className="wordmark">
          <span className="dot" />
          CrossLoop
        </a>
        <div className="navlinks">
          {LINKS.map((l) => (
            <NavLink key={l.to} to={l.to}>
              {l.label}
            </NavLink>
          ))}
        </div>
      </div>
    </nav>
  );
}
