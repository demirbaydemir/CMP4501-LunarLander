import { useData } from "../data";
import { Abstract, Hero } from "../components/home/Intro";
import { Leaderboard } from "../components/home/Leaderboard";
import { Spotlight } from "../components/home/Spotlight";
import { Citation, Effects, Findings, FinalResults, Gallery, Method, Story, Touchdown } from "../components/home/Sections";

export default function Home() {
  const { data, error } = useData();
  return (
    <>
      <Hero />
      {error && <div className="wrap"><div className="notice">{error}</div></div>}
      {data && (
        <>
          <Abstract data={data} />
          <Leaderboard data={data} />
          <Spotlight data={data} />
          <FinalResults data={data} />
          <Effects data={data} />
          <Touchdown data={data} />
          <Story data={data} />
          <Findings data={data} />
          <Method />
          <Gallery data={data} />
          <Citation />
        </>
      )}
    </>
  );
}
