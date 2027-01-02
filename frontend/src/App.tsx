import { RouterProvider, useRoute } from "./components/Router";
import Nav from "./components/Nav";
import Overview from "./pages/Overview";
import Play from "./pages/Play";
import Replay from "./pages/Replay";
import Learning from "./pages/Learning";

function Pages() {
  const route = useRoute();
  switch (route) {
    case "/play":
      return <Play />;
    case "/replay":
      return <Replay />;
    case "/learning":
      return <Learning />;
    default:
      return <Overview />;
  }
}

export default function App() {
  return (
    <RouterProvider>
      <Nav />
      <main>
        <Pages />
      </main>
      <footer>
        <div className="shell">
          <span>CrossLoop — a self-improving, news-driven crossword engine.</span>
          <span className="mono">target band 5–6 / 8</span>
        </div>
      </footer>
    </RouterProvider>
  );
}
