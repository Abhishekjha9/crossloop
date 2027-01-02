import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

function currentPath(): string {
  const hash = window.location.hash.replace(/^#/, "");
  return hash || "/";
}

const RouteContext = createContext<string>("/");

export function RouterProvider({ children }: { children: ReactNode }) {
  const [path, setPath] = useState(currentPath());
  useEffect(() => {
    const onHashChange = () => setPath(currentPath());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);
  return <RouteContext.Provider value={path}>{children}</RouteContext.Provider>;
}

export function useRoute(): string {
  return useContext(RouteContext);
}

export function NavLink({ to, children }: { to: string; children: ReactNode }) {
  const path = useRoute();
  const active = path === to;
  return (
    <a href={`#${to}`} className={active ? "active" : ""}>
      {children}
    </a>
  );
}
